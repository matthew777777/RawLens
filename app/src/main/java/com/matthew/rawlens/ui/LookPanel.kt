// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.animation.TimeInterpolator
import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.Rect
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.PixelCopy
import android.view.SurfaceView
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Look editor over the capture controls (swipe up on them): simple tone sliders, the tone mapper
 * with every one of its options ([MapperOptions]), and the LUT library,
 * with the viewfinder uncovered and showing every change live. On the Tone tab the picture itself
 * is a control too ([ToneTouchOverlay]). Sliders preview while they move and are stored on release.
 *
 * The layout is the same however the phone is held: sliders and buttons stay where they are and
 * their text turns around its own centre ([LookText]), like the rest of the capture controls.
 *
 * Offered when a developed file (JPEG / JXL, with or without DNG) is being saved, and in Encoded
 * Video, where the same three tabs edit the take's grade ([VideoLook]), its output profile and the
 * S-Log3 monitor LUT. Tone stays live during a take; profile and LUT are fixed when it starts.
 */
internal class LookPanel(private val activity: MainActivity) {
    private enum class Tab { TONE, MAPPER, LUTS, FRAME }

    private val controls: LinearLayout = activity.findViewById(R.id.controlPanel)
    private val root = controls.parent as FrameLayout
    private val main = Handler(Looper.getMainLooper())
    private val settle: TimeInterpolator = DecelerateInterpolator(1.8f)

    private var tab = Tab.TONE
    var isOpen = false
        private set
    /** Which look the open panel edits; a mode change closes it. */
    private var video = false
    private var videoEdited = VideoLook()
    private var videoPreviewPosted = false

    // ------------------------------------------------------------------ look being edited

    /** Only the tone fields of this are ours; everything else is re-read when storing. */
    private var edited = JpegOutputSettings()
    private var storePending = false
    private var previewPosted = false

    private fun withEditedTone(target: JpegOutputSettings) = target.copy(
        toneMapper = edited.toneMapper,
        agxLook = edited.agxLook,
        agxContrast = edited.agxContrast,
        agxSaturation = edited.agxSaturation,
        agxPurityBoost = edited.agxPurityBoost,
        agxHuePreservation = edited.agxHuePreservation,
        agxShadowEv = edited.agxShadowEv,
        agxHighlightEv = edited.agxHighlightEv,
        agxGamutCompression = edited.agxGamutCompression,
        highlightShoulder = edited.highlightShoulder,
        toneLook = edited.toneLook,
    )

    /** At most one preview per display frame, however fast touch events arrive. */
    private fun preview(next: JpegOutputSettings) {
        edited = next
        if (previewPosted) return
        previewPosted = true
        panel.postOnAnimation {
            previewPosted = false
            activity.controller.previewAgxLive(edited)
        }
    }

    private val retryStore = Runnable { store() }

    /** The look cannot change under a photo that is still being saved, so keep trying until it is done. */
    private fun store() {
        main.removeCallbacks(retryStore)
        if (activity.isDestroyed) return
        val next = withEditedTone(activity.jpegOutputSettings()).resolvedForPlatform()
        if (!activity.applyPhotoOutputSettings(next)) {
            storePending = true
            main.postDelayed(retryStore, STORE_RETRY_MS)
            return
        }
        storePending = false
        activity.lensPreferences().edit()
            .putString(PhotoToneMapper.PREFERENCE_KEY, next.toneMapper.name)
            .putFloat(MainActivity.KEY_JPEG_AGX_CONTRAST, next.agxContrast)
            .putFloat(MainActivity.KEY_JPEG_AGX_SATURATION, next.agxSaturation)
            .putString(AgxLook.PREFERENCE_KEY, next.agxLook.name)
            .putFloat(MainActivity.KEY_JPEG_AGX_PURITY, next.agxPurityBoost)
            .putFloat(MainActivity.KEY_JPEG_AGX_HUE, next.agxHuePreservation)
            .putFloat(MainActivity.KEY_JPEG_AGX_SHADOW_EV, next.agxShadowEv)
            .putFloat(MainActivity.KEY_JPEG_AGX_HIGHLIGHT_EV, next.agxHighlightEv)
            .putFloat(MainActivity.KEY_JPEG_AGX_GAMUT, next.agxGamutCompression)
            .putFloat(MainActivity.KEY_JPEG_HIGHLIGHT_SHOULDER, next.highlightShoulder)
            .also { next.toneLook.save(it) }
            .apply()
    }

    private fun commit(next: JpegOutputSettings) {
        preview(next)
        store()
    }

    private fun previewVideo(next: VideoLook) {
        videoEdited = next
        if (videoPreviewPosted) return
        videoPreviewPosted = true
        panel.postOnAnimation {
            videoPreviewPosted = false
            activity.refreshVideoLook(videoEdited)
        }
    }

    private fun commitVideo(next: VideoLook) {
        previewVideo(next)
        next.save(activity.lensPreferences().edit()).apply()
    }

    private val videoLibrary get() = EncodedVideoLutLibrary(activity)

    /** The LUT in effect: a stored choice does nothing outside S-Log3. */
    private fun videoLut(): String = if (activity.encodedVideoProfile() == EncodedVideoProfile.SLOG3) videoLibrary.selected
        else EncodedVideoLutLibrary.OFF

    /** The profile, or whether a LUT is baked, changed: the HUD and badge name it. */
    private fun videoFormatChanged() {
        activity.refreshCaptureFormatControl()
        activity.refreshVideoHud()
        activity.updateQuickControls()
    }

    /** Profile and monitor LUT are part of the take's format. */
    private fun takeRunning(): Boolean {
        if (activity.videoRecording) activity.setStatus("CHANGE AFTER THIS TAKE")
        return activity.videoRecording
    }

    // ------------------------------------------------------------------ views

    private fun dp(value: Int) = activity.dp(value)
    private fun color(id: Int) = activity.getColor(id)

    /** How the phone is held, as last shown; 90 and 270 are landscape. */
    private var degrees = 0
    private val sideways get() = degrees % 180 == 90
    /** Turned text needs its length in height: rows are a little taller in landscape. */
    private val rowHeight get() = dp(if (sideways) 56 else 48)
    private val chipHeight get() = dp(if (sideways) 56 else 44)
    /** One size that fits the row height, so neighbouring names never differ in size. */
    private val rowTextSize get() = if (sideways) 11f else 13f
    /** Names of the Style tab share one column; turned ones stand in up to three short lines. */
    private val nameColumn get() = dp(if (sideways) 44 else 104)

    private fun text(label: CharSequence = "") = LookText(activity).apply {
        contentRotation = -degrees.toFloat()
        text = label
    }

    private fun column() = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
    private fun scrolling(content: View) = ScrollView(activity).apply {
        isVerticalScrollBarEnabled = false
        isVerticalFadingEdgeEnabled = true
        setFadingEdgeLength(dp(20))
        addView(content)
    }
    private val toneRows = column()
    private val toneScroll = scrolling(toneRows)
    private val mapperRows = column()
    private val mapperScroll = scrolling(mapperRows)
    /** Mapper picker, always in reach above its scrolling options. */
    private val mapperPicker = FrameLayout(activity)
    private val mapperPage = column().apply {
        addView(mapperPicker, LinearLayout.LayoutParams(match, wrap))
        addView(mapperScroll, LinearLayout.LayoutParams(match, 0, 1f))
    }
    private val cards = LinearLayout(activity).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(12), 0, dp(12), 0)
    }
    private val lutScroll = HorizontalScrollView(activity).apply {
        isHorizontalScrollBarEnabled = false
        isFillViewport = true
        addView(cards, ViewGroup.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT))
    }
    /** The chosen LUT's own adjustments, in the panel instead of a dialog. */
    private val lutAdjustRows = column()
    private val lutAdjustScroll = scrolling(lutAdjustRows)
    private var lutAdjusting = false
    private val toneTab = tabView("Tone", Tab.TONE)
    private val mapperTab = tabView("Style", Tab.MAPPER)
    private val lutTab = tabView("LUTs", Tab.LUTS)
    private val frameTab = tabView("Frame", Tab.FRAME)
    private val frameRows = column()
    private val frameScroll = scrolling(frameRows)
    private val sideAction = textAction("Reset") { onSideAction() }
    private val doneAction = textAction("Done") { close() }

    private val pages = FrameLayout(activity)

    private val panel: LinearLayout = LinearLayout(activity).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundResource(R.drawable.control_panel)
        activity.chromeBlur?.let {
            background = ChromeBlurDrawable(it, this, background, line = Gravity.TOP)
            it.addTarget(this)
        }
        isClickable = true // Nothing reaches the covered controls.
        visibility = View.GONE
        setPadding(0, 0, 0, dp(8))
        addView(View(activity).apply { background = handleShape() },
            LinearLayout.LayoutParams(dp(HANDLE_W), dp(HANDLE_H)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                topMargin = dp(4)
            })
        addView(LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), 0, dp(8), 0)
            addView(toneTab, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
            addView(mapperTab, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
            addView(lutTab, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
            addView(frameTab, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
            addView(View(activity), LinearLayout.LayoutParams(0, 1, 1f))
            addView(sideAction, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
            addView(doneAction, LinearLayout.LayoutParams(wrap, dp(HEADER_DP)))
        })
        addView(pages.apply {
            addView(toneScroll, FrameLayout.LayoutParams(match, match))
            addView(mapperPage, FrameLayout.LayoutParams(match, match))
            addView(lutScroll, FrameLayout.LayoutParams(match, match))
            addView(lutAdjustScroll, FrameLayout.LayoutParams(match, match))
            addView(frameScroll, FrameLayout.LayoutParams(match, match))
        }, LinearLayout.LayoutParams(match, 0, 1f))
    }

    private val toneTouch = ToneTouchOverlay(activity).apply {
        visibility = View.GONE
        sampleLuma = ::sampleDisplayedLuma
        valueOf = { if (video) VideoControl.of(it).read(videoEdited) else ToneControl.of(it).read(edited) }
        onZone = { zone -> highlightRow(zone) }
        onChange = { zone, value, done ->
            if (video) {
                val control = VideoControl.of(zone)
                val next = control.write(videoEdited, value)
                zoneRows[zone]?.show(control.step(next))
                if (done) commitVideo(next) else previewVideo(next)
            } else {
                val next = ToneControl.of(zone).write(edited, value)
                zoneRows[zone]?.show(step(value))
                if (done) commit(next) else preview(next)
            }
        }
    }

    init {
        // Right above the focus overlay: below the top bar, histogram and status, over the picture.
        root.addView(toneTouch, root.indexOfChild(activity.findViewById(R.id.focusMeteringOverlay)) + 1,
            FrameLayout.LayoutParams(0, 0))
        root.addView(panel, root.indexOfChild(controls) + 1, FrameLayout.LayoutParams(match, 0, Gravity.BOTTOM))
        // The blur is drawn for one place on screen: draw it again while the panel slides.
        panel.animate().setUpdateListener { panel.invalidate() }
    }

    private fun handleShape() = GradientDrawable().apply {
        cornerRadius = dp(HANDLE_H) / 2f
        setColor(color(R.color.outline_strong))
    }

    private fun textAction(label: String, onClick: () -> Unit) = text(label).apply {
        textSize = 14f
        gravity = Gravity.CENTER
        setTextColor(color(R.color.accent))
        setPadding(dp(12), 0, dp(12), 0)
        minWidth = dp(48)
        isFocusable = true
        setOnClickListener { onClick() }
    }.pressable()

    private fun tabView(label: String, target: Tab) = text(label).apply {
        textSize = 15f
        gravity = Gravity.CENTER
        setPadding(dp(12), 0, dp(12), 0)
        minWidth = dp(56)
        isFocusable = true
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            select(target)
        }
    }.pressable()

    // ------------------------------------------------------------------ tone tab

    /** Name, slider, number. Live while it moves, stored on release; tap the number to reset. */
    private inner class SliderRow(
        private val title: String,
        private val steps: Int,
        default: Int,
        centered: Boolean,
        /** In pixels. */
        nameWidth: Int,
        valueWidth: Int,
        private val format: (Int) -> String,
        initial: Int,
        private val onMove: (Int) -> Unit,
        private val onStop: (Int) -> Unit,
    ) {
        private val value = text().apply {
            textSize = if (sideways) 12f else 13f
            gravity = Gravity.CENTER_VERTICAL or Gravity.END
            // Digits of equal width: the number does not jitter while it counts.
            fontFeatureSettings = "tnum"
            setTextColor(color(R.color.text_primary))
            isFocusable = true
        }
        private val name = text(title).apply {
            turnedLines = 3
            textSize = rowTextSize
            gravity = Gravity.CENTER_VERTICAL
            setTextColor(color(R.color.text_secondary))
            maxLines = 2
        }
        private val slider = SettingsSlider(activity).apply {
            max = steps
            isCentered = centered
            progress = initial
            defaultProgress = default
            contentDescription = title
            setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                    label(progress)
                    if (fromUser) onMove(progress)
                }
                override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                override fun onStopTrackingTouch(seekBar: SettingsSlider) = onStop(seekBar.progress)
            })
        }
        val view = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), 0, dp(16), 0)
            addView(name, LinearLayout.LayoutParams(nameWidth, match))
            addView(slider, LinearLayout.LayoutParams(0, wrap, 1f))
            addView(value, LinearLayout.LayoutParams(valueWidth, match))
        }

        init {
            label(slider.progress)
            value.setOnClickListener { slider.resetToDefault() }
            value.pressable()
        }

        private fun label(progress: Int) {
            value.text = format(progress)
            value.contentDescription = "$title ${format(progress)}. Tap to reset"
        }

        /** Moves the slider for a drag on the picture; does not preview or store by itself. */
        fun show(step: Int) { slider.progress = step }

        fun highlight(on: Boolean) {
            name.setTextColor(color(if (on) R.color.accent else R.color.text_secondary))
            name.typeface = if (on) android.graphics.Typeface.DEFAULT_BOLD else android.graphics.Typeface.DEFAULT
        }
    }

    private fun step(amount: Float) = (amount * 100f).roundToInt().coerceIn(-100, 100) + 100

    private val zoneRows = HashMap<ToneZone, SliderRow>()

    private fun signed(value: Int) = if (value > 0) "+$value" else if (value < 0) "−${-value}" else "0"

    /** The simple rows: -100..+100 with 0 = untouched in the middle. [read] and [write] use -1..1. */
    private fun simpleRow(title: String, read: (JpegOutputSettings) -> Float,
                          write: (JpegOutputSettings, Float) -> JpegOutputSettings): SliderRow =
        SliderRow(title, steps = 200, default = 100, centered = true, nameWidth = dp(if (sideways) 32 else 78),
            valueWidth = dp(if (sideways) 44 else 48),
            format = { signed(it - 100) }, initial = step(read(edited)),
            onMove = { preview(write(edited, (it - 100) / 100f)) },
            onStop = { commit(write(edited, (it - 100) / 100f)) })
            .also { toneRows.addView(it.view, LinearLayout.LayoutParams(match, rowHeight)) }

    private fun buildTone() {
        toneRows.removeAllViews()
        zoneRows.clear()
        if (video) return buildVideoTone()
        // Values and effect belong to the current mapper. Clarity needs local tone mapping.
        for (control in ToneControl.entries) {
            if (control == ToneControl.CLARITY && !edited.localToneMapping) continue
            val row = simpleRow(control.label, control::read, control::write)
            control.zone?.let { zoneRows[it] = row }
        }
    }

    private fun buildVideoTone() {
        for (control in VideoControl.entries) {
            val brightness = control == VideoControl.BRIGHTNESS
            val row = SliderRow(control.label, steps = if (brightness) VideoControl.GAIN_STEPS else 200,
                default = control.step(VideoLook()), centered = !brightness,
                nameWidth = dp(if (sideways) 32 else 78), valueWidth = dp(if (sideways) 44 else 56),
                format = { if (brightness) activity.formatEncodedVideoGain(control.gain(it)) else signed(it - 100) },
                initial = control.step(videoEdited),
                onMove = { previewVideo(control.atStep(videoEdited, it)) },
                onStop = { commitVideo(control.atStep(videoEdited, it)) })
            toneRows.addView(row.view, LinearLayout.LayoutParams(match, rowHeight))
            control.zone?.let { zoneRows[it] = row }
        }
    }

    // ------------------------------------------------------------------ video style tab

    private fun profileLabel(p: EncodedVideoProfile) = when (p) {
        EncodedVideoProfile.BT709 -> "Rec.709"
        EncodedVideoProfile.SLOG3 -> "S-Log3"
        EncodedVideoProfile.HLG -> "HLG"
        EncodedVideoProfile.ACES -> "ACES"
    }

    private fun note(message: String) = text(message).apply {
        textSize = 12f
        setTextColor(color(R.color.text_secondary))
        setPadding(dp(16), dp(8), dp(16), dp(8))
    }

    private fun buildVideoStyle() {
        val profiles = EncodedVideoProfile.entries
        val current = activity.encodedVideoProfile()
        mapperPicker.removeAllViews()
        mapperPicker.addView(chips(profiles.map(::profileLabel), profiles.indexOf(current)) { i ->
            if (takeRunning()) return@chips
            activity.setEncodedVideoProfile(profiles[i])
            buildVideoStyle()
        })
        mapperRows.removeAllViews()
        mapperRows.addView(note(current.description), LinearLayout.LayoutParams(match, wrap))
        if (current != EncodedVideoProfile.SLOG3) return
        mapperRows.addView(LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), 0, dp(16), 0)
            addView(text("Bake LUT in").apply {
                textSize = rowTextSize
                startRoom = if (sideways) nameColumn else dp(160)
                turnedLines = 3
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                setTextColor(color(R.color.text_secondary))
            }, LinearLayout.LayoutParams(0, match, 1f))
            addView(SettingsSwitch(activity).apply {
                contentDescription = "Bake LUT into the recording"
                isChecked = videoLibrary.bakeIntoRecording
                isEnabled = !activity.videoRecording
                setOnCheckedChangeListener { _, on ->
                    videoLibrary.bakeIntoRecording = on
                    videoFormatChanged()
                }
            })
        }, LinearLayout.LayoutParams(match, rowHeight))
        mapperRows.addView(note("Off: the LUT is for viewing only and the file stays S-Log3. " +
            "On: an imported LUT is recorded into the file."), LinearLayout.LayoutParams(match, wrap))
    }

    // ------------------------------------------------------------------ mapper tab

    /** Everything beyond the mapper and its look stays folded until asked for. */
    private var fineTune = false

    /** Open group of a mapper with many options. One at a time, so only its sliders exist. */
    private var openGroup: String? = null

    private fun chip(label: String, on: Boolean, onClick: () -> Unit) = text(if (on && !sideways) "✓ $label" else label).apply {
        sidewaysWidth = dp(48)
        turnedLines = 2
        textSize = if (sideways) 12f else 13f
        gravity = Gravity.CENTER
        maxLines = 1
        isSelected = on
        isFocusable = true
        contentDescription = label
        setPadding(dp(12), 0, dp(12), 0)
        setTextColor(color(if (on) R.color.accent else R.color.text_secondary))
        // Turned, a tick would push the name onto a second line: the fill marks the choice instead.
        background = outline(on, dp(12)).apply { if (on && sideways) setColor(color(R.color.quick_gold_surface)) }
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            onClick()
        }
    }.pressable()

    private val chipGap get() = dp(if (sideways) 4 else 2)

    /** Chips that scroll sideways when they do not fit; the chosen one is brought into view. */
    private fun chips(labels: List<String>, selected: Int, onPick: (Int) -> Unit): View {
        val row = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            // Turned labels wrap differently in the hidden layout: baseline alignment would push
            // every chip but one down and the row would clip them (Frame tab in landscape).
            isBaselineAligned = false
            setPadding(dp(12), chipGap, dp(12), chipGap)
        }
        labels.forEachIndexed { i, label ->
            row.addView(chip(label, i == selected) { if (i != selected) onPick(i) },
                LinearLayout.LayoutParams(wrap, chipHeight, 1f).apply { setMargins(dp(4), 0, dp(4), 0) })
        }
        return HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            addView(row)
            if (selected > 0) post { scrollTo((row.getChildAt(selected).left - dp(40)).coerceAtLeast(0), 0) }
        }
    }

    private var openHeading: View? = null

    private fun buildMapper(keepScroll: Boolean = false) {
        if (video) return buildVideoStyle()
        val scroll = if (keepScroll) mapperScroll.scrollY else 0
        val mappers = PhotoToneMapper.selectable
        mapperPicker.removeAllViews()
        mapperPicker.addView(chips(mappers.map { it.label }, mappers.indexOf(edited.toneMapper)) { i ->
            openGroup = null
            commit(edited.copy(toneMapper = mappers[i]))
            buildMapper()
        })
        mapperRows.removeAllViews()
        val defaults = MapperOptions.reset(edited)
        MapperOptions.presets(edited.toneMapper).forEach { addOption(it, defaults) }
        mapperRows.addView(foldHeading("Fine-tune", fineTune) {
            fineTune = !fineTune
            buildMapper()
        }, LinearLayout.LayoutParams(match, rowHeight))
        val groups = if (fineTune) MapperOptions.fineTune(edited.toneMapper).groupBy { it.group } else emptyMap()
        if (fineTune && openGroup !in groups.keys) openGroup = groups.keys.first()
        for ((group, options) in groups) {
            val open = group == openGroup
            // A mapper with a single group needs no heading: its chip above already names it.
            if (groups.size > 1) mapperRows.addView(groupHeading(group, open), LinearLayout.LayoutParams(match, rowHeight))
            if (open) options.forEach { addOption(it, defaults) }
        }
        mapperScroll.post { mapperScroll.scrollTo(0, scroll) }
    }

    private fun foldHeading(title: String, open: Boolean, onClick: () -> Unit): View =
        if (sideways) turnedHeading(title, open, onClick) else text(if (open) "▾  $title" else "▸  $title").apply {
        startRoom = dp(160)
        textSize = 14f
        gravity = Gravity.CENTER_VERTICAL
        isFocusable = true
        contentDescription = "$title, ${if (open) "open" else "closed"}"
        setTextColor(color(if (open) R.color.text_primary else R.color.text_secondary))
        setPadding(dp(16), 0, dp(16), 0)
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            onClick()
        }
    }

    /** Landscape: the name in the column of the names below it, a line across, and an arrow at the end. */
    private fun turnedHeading(title: String, open: Boolean, onClick: () -> Unit) = LinearLayout(activity).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(16), 0, dp(16), 0)
        isFocusable = true
        contentDescription = "$title, ${if (open) "open" else "closed"}"
        val ink = color(if (open) R.color.text_primary else R.color.text_secondary)
        addView(text(title).apply {
            textSize = rowTextSize
            turnedLines = 3
            setTextColor(ink)
        }, LinearLayout.LayoutParams(nameColumn, match))
        addView(View(activity).apply { setBackgroundColor(color(R.color.outline)) },
            LinearLayout.LayoutParams(0, dp(1), 1f).apply { setMargins(dp(12), 0, dp(4), 0) })
        addView(text("›").apply {
            // Points on when closed, down when open.
            if (open) contentRotation += 90f
            gravity = Gravity.CENTER
            textSize = 20f
            setTextColor(ink)
        }, LinearLayout.LayoutParams(dp(40), dp(40)))
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            onClick()
        }
    }.pressable()

    /** One of a mapper's groups: opening it closes the others and brings it to the top. */
    private fun groupHeading(group: String, open: Boolean): View = foldHeading(group, open) {
        if (!open) {
            openGroup = group
            buildMapper()
            mapperScroll.post { openHeading?.let { mapperScroll.scrollTo(0, it.top) } }
        }
    }.also { if (open) openHeading = it }

    private fun addOption(option: MapperOption, defaults: JpegOutputSettings) {
        when (option) {
            is MapperOption.Amount -> mapperRows.addView(SliderRow(option.label, steps = option.steps,
                default = option.step(defaults), centered = option.min < 0f && option.max == -option.min,
                nameWidth = nameColumn, valueWidth = dp(if (sideways) 44 else 60), format = { option.format(option.value(it)) },
                initial = option.step(edited), onMove = { preview(option.write(edited, option.value(it))) },
                onStop = { commit(option.write(edited, option.value(it))) }).view,
                LinearLayout.LayoutParams(match, rowHeight))
            is MapperOption.Choice -> {
                val label = text(option.label).apply {
                    turnedLines = 3
                    textSize = rowTextSize
                    setTextColor(color(R.color.text_secondary))
                    setPadding(dp(16), dp(6), dp(16), dp(2))
                }
                val picks = chips(option.choices, option.read(edited)) { i ->
                    commit(option.write(edited, i))
                    // A preset moves other sliders too.
                    buildMapper(keepScroll = true)
                }
                if (!sideways) {
                    if (degrees == 180) label.startRoom = dp(160)
                    mapperRows.addView(label)
                    mapperRows.addView(picks)
                } else mapperRows.addView(LinearLayout(activity).apply {
                    // The turned name is as tall as the chips, so it sits beside them.
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(dp(16), 0, 0, 0)
                    addView(label, LinearLayout.LayoutParams(nameColumn, match))
                    addView(picks, LinearLayout.LayoutParams(0, wrap, 1f))
                }, LinearLayout.LayoutParams(match, chipHeight + 2 * chipGap))
            }
            is MapperOption.Toggle -> if (degrees != 0) mapperRows.addView(LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(16), 0, dp(16), 0)
                addView(text(option.label).apply {
                    textSize = rowTextSize
                    startRoom = if (sideways) nameColumn else dp(160)
                    turnedLines = 3
                    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                    setTextColor(color(R.color.text_secondary))
                }, LinearLayout.LayoutParams(0, match, 1f))
                addView(SettingsSwitch(activity).apply {
                    contentDescription = option.label
                    isChecked = option.read(edited)
                    setOnCheckedChangeListener { _, on -> commit(option.write(edited, on)) }
                })
            }, LinearLayout.LayoutParams(match, rowHeight)) else mapperRows.addView(SettingsSwitch(activity).apply {
                text = option.label
                textSize = 13f
                isChecked = option.read(edited)
                setTextColor(color(R.color.text_secondary))
                setPadding(dp(16), 0, dp(16), 0)
                setOnCheckedChangeListener { _, on -> commit(option.write(edited, on)) }
            }, LinearLayout.LayoutParams(match, dp(48)))
        }
    }

    private fun resetMapper() {
        panel.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        if (video) {
            if (takeRunning()) return
            activity.setEncodedVideoProfile(EncodedVideoProfile.BT709)
            return buildVideoStyle()
        }
        commit(MapperOptions.reset(edited))
        buildMapper(keepScroll = true)
    }

    private fun outline(on: Boolean, radius: Int) = GradientDrawable().apply {
        cornerRadius = radius.toFloat()
        setColor(color(R.color.surface_container))
        setStroke(dp(if (on) 2 else 1), color(if (on) R.color.accent else R.color.outline))
    }

    private fun highlightRow(zone: ToneZone?) {
        zoneRows.forEach { (z, row) -> row.highlight(z == zone) }
        val row = zoneRows[zone]?.view ?: return
        // Only as far as needed to show the row the finger is moving.
        row.requestRectangleOnScreen(Rect(0, 0, row.width, row.height))
    }

    private fun resetTone() {
        panel.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        if (video) commitVideo(VideoLook()) else commit(ToneControl.reset(edited))
        buildTone()
    }

    // ------------------------------------------------------------------ LUT tab

    /** Viewfinder picture without a LUT, upright as shown; every card grades this one. */
    private var scene: IntArray? = null
    private var sceneRequest = 0
    private var cardGeneration = 0
    private var choosing: String? = null

    private fun buildCards() {
        if (video) return buildVideoCards()
        val generation = ++cardGeneration
        val library = activity.photoLuts.library
        val selected = choosing ?: activity.photoLuts.selected
        cards.removeAllViews()
        val ids = listOf(EncodedVideoLutLibrary.OFF) + library.entries().map { it.name }
        for (id in ids) {
            val off = id == EncodedVideoLutLibrary.OFF
            val name = if (off) "No LUT" else library.title(id).removeSuffix(".cube").removeSuffix(".CUBE")
            val picture = ImageView(activity).apply { scaleType = ImageView.ScaleType.CENTER_CROP }
            val card = card(picture, name, id == selected)
            card.contentDescription = name + if (off) "" else ". Hold to remove"
            card.setOnClickListener {
                if (id == (choosing ?: activity.photoLuts.selected)) return@setOnClickListener
                card.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                choosing = id
                buildCards()
                activity.updatePhotoLut({ choosing = null; onLutsChanged() }) { id to library.load(id) }
            }
            if (!off) card.setOnLongClickListener {
                activity.confirmRemovePhotoLut(id) { thumbnails.remove(id); onLutsChanged() }
                true
            }
            fillThumbnail(picture, id, library, generation)
        }
        val plus = TextView(activity).apply {
            text = "+"
            textSize = 28f
            gravity = Gravity.CENTER
            setTextColor(color(R.color.accent))
        }
        card(plus, "Import .cube", false).setOnClickListener { activity.pickPhotoLut() }
        updateSideAction()
    }

    private fun buildVideoCards() {
        val generation = ++cardGeneration
        val library = videoLibrary
        val selected = videoLut()
        cards.removeAllViews()
        val ids = listOf(EncodedVideoLutLibrary.OFF, EncodedVideoLutLibrary.TECHNICAL) + library.entries().map { it.name }
        for (id in ids) {
            val builtIn = id == EncodedVideoLutLibrary.OFF || id == EncodedVideoLutLibrary.TECHNICAL
            val name = when (id) {
                EncodedVideoLutLibrary.OFF -> "No LUT"
                EncodedVideoLutLibrary.TECHNICAL -> "709 assist"
                else -> library.title(id).removeSuffix(".cube").removeSuffix(".CUBE")
            }
            val picture = ImageView(activity).apply { scaleType = ImageView.ScaleType.CENTER_CROP }
            val card = card(picture, name, id == selected)
            card.contentDescription = name + if (builtIn) "" else ". Hold to remove"
            card.setOnClickListener {
                if (id == videoLut() || takeRunning()) return@setOnClickListener
                card.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                videoLibrary.selected = id
                // Monitor LUTs grade S-Log3: picking one is asking for it.
                if (id != EncodedVideoLutLibrary.OFF && activity.encodedVideoProfile() != EncodedVideoProfile.SLOG3) {
                    activity.setEncodedVideoProfile(EncodedVideoProfile.SLOG3)
                }
                videoFormatChanged()
                buildCards()
                // The pick cut short the copy of the unassisted picture: take it again.
                if (scene == null) grabScene()
            }
            if (!builtIn) card.setOnLongClickListener {
                if (!takeRunning()) confirmRemoveVideoLut(id)
                true
            }
            fillThumbnail(picture, id, library, generation)
        }
        val plus = TextView(activity).apply {
            text = "+"
            textSize = 28f
            gravity = Gravity.CENTER
            setTextColor(color(R.color.accent))
        }
        card(plus, "Import .cube", false).setOnClickListener { activity.pickEncodedVideoLut() }
        updateSideAction()
    }

    private fun confirmRemoveVideoLut(id: String) {
        val library = videoLibrary
        RawLensDialogBuilder(activity).setTitle("Remove ${library.title(id)}?")
            .setMessage("Deletes this LUT from RawLens for photos and video. Saved files are not changed.")
            .setPositiveButton("Remove") { _, _ ->
                runCatching { library.remove(id) }.onFailure { activity.setStatus("COULD NOT REMOVE LUT") }
                thumbnails.remove(id)
                videoFormatChanged()
                // Photos share the library.
                if (activity.photoLuts.selected == id) activity.updatePhotoLut { EncodedVideoLutLibrary.OFF to null }
                onLutsChanged()
            }
            .setNegativeButton("Cancel", null).show()
    }

    /** The monitor LUT's strength; the only adjustment a video LUT has. */
    private fun buildVideoLutAdjust() {
        lutAdjustRows.removeAllViews()
        val id = videoLibrary.selected
        lutAdjustRows.addView(foldHeading(videoLibrary.title(id), true) { showLutAdjust(false) },
            LinearLayout.LayoutParams(match, rowHeight))
        fun store(percent: Int) {
            videoLibrary.intensity = percent / 100f
            activity.refreshVideoLook()
        }
        val row = SliderRow("Strength", steps = 100, default = 100, centered = false,
            nameWidth = dp(if (sideways) 32 else 78), valueWidth = dp(if (sideways) 44 else 56),
            format = { "$it %" }, initial = (videoLibrary.intensity * 100f).roundToInt(),
            // Baking a strength into the cube is too slow to follow the finger.
            onMove = {}, onStop = ::store)
        lutAdjustRows.addView(row.view, LinearLayout.LayoutParams(match, rowHeight))
    }

    private fun card(content: View, name: String, selected: Boolean): LinearLayout {
        // The name runs along the edge that is the bottom one as the phone is held.
        val nameFirst = degrees == 180 || degrees == 270
        val view = LinearLayout(activity).apply {
            orientation = if (sideways) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
            isSelected = selected
            isFocusable = true
            addView(FrameLayout(activity).apply {
                clipToOutline = true
                background = GradientDrawable().apply {
                    cornerRadius = dp(CARD_RADIUS).toFloat()
                    setColor(color(R.color.surface_container))
                }
                addView(content, FrameLayout.LayoutParams(match, match))
                if (selected) {
                    foreground = GradientDrawable().apply {
                        cornerRadius = dp(CARD_RADIUS).toFloat()
                        setStroke(dp(2), color(R.color.accent))
                    }
                    addView(text("✓").apply {
                        turnedInset = 0
                        textSize = 12f
                        gravity = Gravity.CENTER
                        setTextColor(color(R.color.accent_dark))
                        background = GradientDrawable().apply {
                            shape = GradientDrawable.OVAL
                            setColor(color(R.color.accent))
                        }
                    }, FrameLayout.LayoutParams(dp(20), dp(20), when (degrees) {
                        // Top right as the phone is held.
                        90 -> Gravity.TOP or Gravity.LEFT
                        180 -> Gravity.BOTTOM or Gravity.LEFT
                        270 -> Gravity.BOTTOM or Gravity.RIGHT
                        else -> Gravity.TOP or Gravity.END
                    }).apply {
                        setMargins(dp(6), dp(6), dp(6), dp(6))
                    })
                }
            }, if (sideways) LinearLayout.LayoutParams(0, match, 1f) else LinearLayout.LayoutParams(match, 0, 1f))
            addView(text(name).apply {
                turnedInset = dp(2)
                textSize = 11f
                gravity = Gravity.CENTER
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                setTextColor(color(if (selected) R.color.text_primary else R.color.text_secondary))
            }, if (nameFirst) 0 else -1,
                if (sideways) LinearLayout.LayoutParams(dp(CARD_NAME), match) else LinearLayout.LayoutParams(match, dp(CARD_NAME)))
        }.pressable()
        cards.addView(view, LinearLayout.LayoutParams(dp(if (sideways) CARD_W + CARD_NAME else CARD_W), match).apply {
            // Wider gaps in landscape: a name there would otherwise stand as close to the next card as to its own.
            val side = dp(if (sideways) 8 else 4)
            setMargins(side, dp(4), side, 0)
        })
        return view
    }

    private fun fillThumbnail(target: ImageView, id: String, library: EncodedVideoLutLibrary, generation: Int) {
        val pixels = scene ?: return
        worker.execute {
            if (generation != cardGeneration) return@execute
            val graded = if (id == EncodedVideoLutLibrary.OFF) pixels
            else if (id == EncodedVideoLutLibrary.TECHNICAL) IntArray(pixels.size) { technical709(pixels[it]) }
            else runCatching {
                (thumbnails[id] ?: LutThumbnail(requireNotNull(library.load(id))).also { thumbnails[id] = it }).apply(pixels)
            }.onFailure { Log.w(TAG, "LUT card failed", it) }.getOrNull() ?: return@execute
            val bitmap = Bitmap.createBitmap(graded, THUMB_W, THUMB_H, Bitmap.Config.ARGB_8888)
            main.post { if (generation == cardGeneration) target.setImageBitmap(bitmap) }
        }
    }

    /**
     * Copies the picture for the cards. A selected LUT is already in it, so that LUT is lifted
     * from the preview for a few frames first; the saved look is not touched.
     */
    private fun grabScene() {
        val request = ++sceneRequest
        if (video) return grabVideoScene(request)
        val graded = activity.jpegOutputSettings().photoLut != null
        if (graded) activity.controller.previewAgxLive(withEditedTone(activity.jpegOutputSettings()).copy(photoLut = null))
        main.postDelayed({
            if (request != sceneRequest || !isOpen) return@postDelayed
            val bitmap = Bitmap.createBitmap(THUMB_W, THUMB_H, Bitmap.Config.ARGB_8888)
            copyPicture(null, bitmap) { ok ->
                if (graded && isOpen) activity.controller.previewAgxLive(withEditedTone(activity.jpegOutputSettings()))
                if (ok && request == sceneRequest) {
                    scene = IntArray(THUMB_W * THUMB_H).also { bitmap.getPixels(it, 0, THUMB_W, 0, 0, THUMB_W, THUMB_H) }
                    if (isOpen && tab == Tab.LUTS) buildCards()
                }
            }
        }, if (graded || activity.focusPeakingOverlay.isShown) LUT_OFF_MS else 0L)   // focus lines leave the picture first
    }

    /** Cards grade the S-Log3 picture, so the viewfinder shows it unassisted while it is copied. */
    private fun grabVideoScene(request: Int) {
        // A take's monitor cannot be switched; its cards stay plain.
        if (activity.videoRecording) return
        activity.controller.setVideoLook(VideoVfLook(EncodedVideoProfile.SLOG3, videoEdited))
        main.postDelayed({
            if (request != sceneRequest || !isOpen) return@postDelayed
            val bitmap = Bitmap.createBitmap(THUMB_W, THUMB_H, Bitmap.Config.ARGB_8888)
            copyPicture(null, bitmap) { ok ->
                activity.refreshVideoLook()
                if (ok && request == sceneRequest) {
                    scene = IntArray(THUMB_W * THUMB_H).also { bitmap.getPixels(it, 0, THUMB_W, 0, 0, THUMB_W, THUMB_H) }
                    if (isOpen && tab == Tab.LUTS && !lutAdjusting) buildCards()
                }
            }
        }, LUT_OFF_MS)
    }

    /** The library or the chosen LUT changed (also after the file picker returns). */
    fun onLutsChanged() {
        if (!isOpen) return
        if (!video) edited = withEditedTone(activity.jpegOutputSettings())
        if (tab == Tab.LUTS && !lutAdjusting) buildCards()
    }

    // ------------------------------------------------------------------ picture access

    private fun picture(): SurfaceView? =
        listOf<SurfaceView>(activity.findViewById<EncodedVideoPreviewView>(R.id.recordPreview),
            activity.findViewById<RawViewfinder>(R.id.rawViewfinder),
            activity.findViewById<BguViewfinder>(R.id.bguViewfinder))
            .firstOrNull { it.visibility == View.VISIBLE && it.width > 0 && it.holder.surface.isValid }

    private fun copyPicture(source: Rect?, into: Bitmap, done: (Boolean) -> Unit) {
        val view = picture() ?: return done(false)
        try {
            PixelCopy.request(view, source, into, { done(it == PixelCopy.SUCCESS) }, main)
        } catch (e: IllegalArgumentException) {
            Log.w(TAG, "viewfinder copy failed", e)
            done(false)
        }
    }

    /** Average brightness the user sees around a point of the touch overlay (0..1). */
    private fun sampleDisplayedLuma(x: Float, y: Float, result: (Float?) -> Unit) {
        val view = picture() ?: return result(null)
        // PixelCopy reads surface pixels, which need not match view pixels.
        val frame = view.holder.surfaceFrame
        val cx = (x / view.width * frame.width()).toInt()
        val cy = (y / view.height * frame.height()).toInt()
        val half = (dp(8).toFloat() / view.width * frame.width()).toInt().coerceAtLeast(2)
        val area = Rect(cx - half, cy - half, cx + half, cy + half)
        if (!area.intersect(0, 0, frame.width(), frame.height())) return result(null)
        val patch = Bitmap.createBitmap(8, 8, Bitmap.Config.ARGB_8888)
        copyPicture(area, patch) { ok ->
            if (!ok) return@copyPicture result(null)
            val px = IntArray(64).also { patch.getPixels(it, 0, 8, 0, 0, 8, 8) }
            result(px.sumOf {
                (.2126 * (it shr 16 and 255) + .7152 * (it shr 8 and 255) + .0722 * (it and 255)) / 255.0
            }.toFloat() / 64f)
        }
    }

    // ------------------------------------------------------------------ open / close

    private fun available() =
        if (activity.isVideoMode) activity.encodedVideoEnabled else activity.scopeAgxApplied()

    /** Mode or file format changed: show the pull handle only where the panel works. */
    fun onAvailabilityChanged() {
        val on = available()
        controls.foreground = if (!on) null else LayerDrawable(arrayOf(handleShape())).apply {
            setLayerGravity(0, Gravity.TOP or Gravity.CENTER_HORIZONTAL)
            setLayerSize(0, dp(HANDLE_W), dp(HANDLE_H))
            setLayerInsetTop(0, dp(3))
        }
        if (!on || video != activity.isVideoMode) close()
    }

    private val backCallback by lazy {
        if (android.os.Build.VERSION.SDK_INT < 33) null
        else android.window.OnBackInvokedCallback { close() }
    }

    fun open() {
        if (isOpen) return
        if (!available()) {
            activity.setStatus(if (activity.isVideoMode) "LOOK PANEL NEEDS ENCODED VIDEO" else "LOOK PANEL NEEDS JPEG OR JXL")
            return
        }
        activity.closeFloatingPanels()
        isOpen = true
        video = activity.isVideoMode
        if (video) {
            videoEdited = activity.videoLook()
            if (tab == Tab.FRAME) tab = Tab.TONE // Frames are for saved photos.
        } else if (!storePending) edited = activity.jpegOutputSettings()
        scene = null
        frameTab.visibility = if (video) View.GONE else View.VISIBLE
        // A viewfinder pinned to the plain RAW view would hide every change; unpin it while editing.
        activity.controller.setVfPreviewMode(VfPreviewMode.JPEG)
        if (picture() == null) activity.setStatus("LIVE LOOK NEEDS THE RAW VIEWFINDER")

        val box = activity.findViewById<View>(R.id.viewfinder)
        toneTouch.layoutParams = FrameLayout.LayoutParams(box.width, box.height, Gravity.TOP or Gravity.START).apply {
            leftMargin = box.left
            topMargin = box.top
        }
        // Exactly the controls it replaces, so the picture is not covered.
        // Beside a square screen's rail it takes the lower part of the picture instead.
        val rail = activity.squareRailPx
        val height = if (rail > 0) root.height * 45 / 100 else controls.height
        panel.layoutParams = FrameLayout.LayoutParams(if (rail > 0) root.width - rail else match, height,
            Gravity.BOTTOM or Gravity.LEFT)
        controls.importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
        turnHeader()
        select(tab)
        panel.animate().cancel()
        if (panel.visibility != View.VISIBLE) panel.translationY = height.toFloat()
        panel.visibility = View.VISIBLE
        panel.animate().translationY(0f).setDuration(220L).setInterpolator(settle).withEndAction(null).start()
        panel.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        if (android.os.Build.VERSION.SDK_INT >= 33) backCallback?.let {
            activity.onBackInvokedDispatcher.registerOnBackInvokedCallback(0, it)
        }
    }

    fun close() {
        if (!isOpen) return
        isOpen = false
        sceneRequest++
        cardGeneration++
        toneTouch.visibility = View.GONE
        toneTouch.stop()
        controls.importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_AUTO
        if (android.os.Build.VERSION.SDK_INT >= 33) backCallback?.let {
            activity.onBackInvokedDispatcher.unregisterOnBackInvokedCallback(it)
        }
        // Back to the user's own viewfinder choice, and to the stored look if a card grab was interrupted.
        if (video) {
            activity.refreshVideoLook()
        } else {
            activity.controller.previewAgxLive(withEditedTone(activity.jpegOutputSettings()))
        }
        activity.controller.setVfPreviewMode(activity.vfPreviewModeChoice().first)
        panel.animate().cancel()
        panel.animate().translationY(panel.height.toFloat()).setDuration(160L).setInterpolator(settle)
            .withEndAction { if (!isOpen) panel.visibility = View.GONE }.start()
    }

    private var fingerDown = false

    /** The phone was turned. A slider in use keeps its finger: the text turns after it lifts. */
    fun onOrientationChanged() {
        if (!isOpen || fingerDown || degrees == activity.deviceOrientationDegreesForUi()) return
        turnHeader()
        when (tab) {
            Tab.TONE -> buildTone()
            Tab.MAPPER -> buildMapper(keepScroll = true)
            Tab.LUTS -> if (lutAdjusting) buildLutAdjust() else buildCards()
            Tab.FRAME -> buildFrame()
        }
        toneTouch.invalidate()
        pages.animate().cancel()
        pages.alpha = 0f
        pages.animate().alpha(1f).setDuration(140L).start()
    }

    private fun turnHeader() {
        degrees = activity.deviceOrientationDegreesForUi()
        for (view in listOf(toneTab, mapperTab, lutTab, frameTab, sideAction, doneAction)) view.contentRotation = -degrees.toFloat()
        styleTabs()
    }

    private fun styleTabs() {
        toneTab.stylePanelTab(tab == Tab.TONE, degrees)
        mapperTab.stylePanelTab(tab == Tab.MAPPER, degrees)
        lutTab.stylePanelTab(tab == Tab.LUTS, degrees)
        frameTab.stylePanelTab(tab == Tab.FRAME, degrees)
    }

    private fun select(next: Tab) {
        tab = next
        lutAdjusting = false
        styleTabs()
        toneScroll.visibility = if (next == Tab.TONE) View.VISIBLE else View.GONE
        mapperPage.visibility = if (next == Tab.MAPPER) View.VISIBLE else View.GONE
        lutScroll.visibility = if (next == Tab.LUTS) View.VISIBLE else View.GONE
        lutAdjustScroll.visibility = View.GONE
        frameScroll.visibility = if (next == Tab.FRAME) View.VISIBLE else View.GONE
        // On the other tabs the picture keeps its usual tap to focus.
        toneTouch.visibility = if (next == Tab.TONE && isOpen) View.VISIBLE else View.GONE
        if (next != Tab.TONE) toneTouch.stop()
        when (next) {
            Tab.TONE -> { buildTone(); toneTouch.showIntro() }
            Tab.MAPPER -> buildMapper()
            Tab.LUTS -> { buildCards(); grabScene() }
            Tab.FRAME -> buildFrame()
        }
        updateSideAction()
    }

    private fun adjustableLut(): Boolean = if (!video) activity.photoLuts.selected != EncodedVideoLutLibrary.OFF
        else videoLut().let {
            it != EncodedVideoLutLibrary.OFF && it != EncodedVideoLutLibrary.TECHNICAL && !activity.videoRecording
        }

    private fun updateSideAction() {
        sideAction.text = if (tab == Tab.LUTS && !lutAdjusting) "Adjust" else "Reset"
        sideAction.visibility = if (tab != Tab.LUTS || adjustableLut()) View.VISIBLE else View.INVISIBLE
    }

    private fun onSideAction() {
        when (tab) {
            Tab.TONE -> resetTone()
            Tab.MAPPER -> resetMapper()
            Tab.LUTS -> if (lutAdjusting) resetLutAdjust() else showLutAdjust(true)
            Tab.FRAME -> resetFrame()
        }
    }

    // ------------------------------------------------------------------ frame tab

    /** Opens straight on the Frame tab (long press on the quick panel's FRAME tile). */
    fun openFrame() {
        tab = Tab.FRAME
        if (isOpen) select(Tab.FRAME) else open()
    }

    /** The frame was changed elsewhere (quick tile): show it if this tab is up. */
    fun onFrameChanged() {
        if (isOpen && tab == Tab.FRAME) buildFrame()
    }

    private val framePrefs get() = activity.getSharedPreferences(MainActivity.PREFS_NAME, android.content.Context.MODE_PRIVATE)

    private fun frameStored(status: String) {
        activity.updateQuickControls()
        activity.setStatus(status)
    }

    /** Saved-photo frame: style chips, border size, and what the card shows. Never on the DNG. */
    private fun buildFrame() {
        val scroll = frameScroll.scrollY
        frameRows.removeAllViews()
        val frame = FrameBorder.prefs(activity)
        val styles = FrameStyle.entries
        frameRows.addView(chips(styles.map { it.label }, styles.indexOf(frame.style)) { i ->
            FrameBorder.setStyle(activity, styles[i])
            frameStored("FRAME • ${styles[i].label.uppercase(java.util.Locale.US)}")
            buildFrame()
        }, LinearLayout.LayoutParams(match, wrap))
        if (frame.style != FrameStyle.OFF) {
            fun sizeLabel(steps: Int) = if (steps <= 0) "Auto" else "%.1f %%".format(java.util.Locale.US, steps / 2f)
            val value = text(sizeLabel((frame.percent * 2).roundToInt())).apply {
                textSize = rowTextSize
                gravity = Gravity.CENTER_VERTICAL or Gravity.END
                fontFeatureSettings = "tnum"
                setTextColor(color(R.color.text_primary))
            }
            frameRows.addView(LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(16), 0, dp(16), 0)
                addView(text("Border").apply {
                    textSize = rowTextSize
                    gravity = Gravity.CENTER_VERTICAL
                    setTextColor(color(R.color.text_secondary))
                }, LinearLayout.LayoutParams(dp(if (sideways) 32 else 78), match))
                addView(SettingsSlider(activity).apply {
                    max = (FrameBorder.MAX_PERCENT * 2).toInt() // 0.5 % steps, 0 = auto
                    progress = (frame.percent * 2).roundToInt()
                    contentDescription = "Border size"
                    setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                        override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                            value.text = sizeLabel(progress)
                        }
                        override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                        override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                            framePrefs.edit().putFloat(FrameBorder.KEY_PERCENT, seekBar.progress / 2f).apply()
                            frameStored("BORDER • ${sizeLabel(seekBar.progress).uppercase(java.util.Locale.US)}")
                        }
                    })
                }, LinearLayout.LayoutParams(0, match, 1f))
                addView(value, LinearLayout.LayoutParams(dp(if (sideways) 44 else 56), match))
            }, LinearLayout.LayoutParams(match, rowHeight))
            frameSwitch("Dark frame", FrameBorder.KEY_DARK, frame.dark)
            if (frame.style != FrameStyle.WHITE) {
                frameSwitch("Date and time", FrameBorder.KEY_SHOW_DATE, frame.showDate)
                frameSwitch("Location (GPS)", FrameBorder.KEY_SHOW_GPS, frame.showGps)
            }
        }
        frameRows.addView(text(
            "On saved JPEG / JXL only, not in the viewfinder. The DNG is never framed; Ultra HDR skips it."
        ).apply {
            textSize = 12f
            setTextColor(color(R.color.text_secondary))
            setPadding(dp(16), dp(8), dp(16), dp(8))
        }, LinearLayout.LayoutParams(match, wrap))
        frameScroll.post { frameScroll.scrollTo(0, scroll) }
    }

    private fun frameSwitch(label: String, key: String, on: Boolean) {
        frameRows.addView(LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), 0, dp(16), 0)
            addView(text(label).apply {
                textSize = rowTextSize
                startRoom = if (sideways) nameColumn else dp(160)
                turnedLines = 3
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                setTextColor(color(R.color.text_secondary))
            }, LinearLayout.LayoutParams(0, match, 1f))
            addView(SettingsSwitch(activity).apply {
                contentDescription = label
                isChecked = on
                setOnCheckedChangeListener { _, checked ->
                    framePrefs.edit().putBoolean(key, checked).apply()
                    frameStored("${label.uppercase(java.util.Locale.US)} • ${if (checked) "ON" else "OFF"}")
                }
            })
        }, LinearLayout.LayoutParams(match, rowHeight))
    }

    private fun resetFrame() {
        panel.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        framePrefs.edit().putFloat(FrameBorder.KEY_PERCENT, 0f).putBoolean(FrameBorder.KEY_DARK, false)
            .putBoolean(FrameBorder.KEY_SHOW_DATE, true).putBoolean(FrameBorder.KEY_SHOW_GPS, false).apply()
        FrameBorder.setStyle(activity, FrameBorder.prefs(activity).style)
        frameStored("FRAME RESET")
        buildFrame()
    }

    // ------------------------------------------------------------------ LUT adjust page

    private fun showLutAdjust(on: Boolean) {
        lutAdjusting = on && if (video) adjustableLut() else activity.photoLuts.current() != null
        lutScroll.visibility = if (lutAdjusting) View.GONE else View.VISIBLE
        lutAdjustScroll.visibility = if (lutAdjusting) View.VISIBLE else View.GONE
        if (lutAdjusting) buildLutAdjust() else buildCards()
        updateSideAction()
    }

    private class LutField(val label: String, val get: (PhotoLutAdjustments) -> Int,
                           val set: (PhotoLutAdjustments, Int) -> PhotoLutAdjustments)

    private val lutFields = listOf(
        LutField("Saturation", { it.saturation }) { a, v -> a.copy(saturation = v) },
        LutField("Vibrance", { it.vibrance }) { a, v -> a.copy(vibrance = v) },
        LutField("Contrast", { it.contrast }) { a, v -> a.copy(contrast = v) },
        LutField("Highlights", { it.highlights }) { a, v -> a.copy(highlights = v) },
        LutField("Shadows", { it.shadows }) { a, v -> a.copy(shadows = v) },
        LutField("Warmth", { it.warmth }) { a, v -> a.copy(warmth = v) },
        LutField("Tint", { it.tint }) { a, v -> a.copy(tint = v) },
    )

    private fun buildLutAdjust() {
        if (video) return buildVideoLutAdjust()
        lutAdjustRows.removeAllViews()
        val look = activity.photoLuts.current() ?: return showLutAdjust(false)
        edited = edited.copy(photoLut = activity.jpegOutputSettings().photoLut ?: look)
        lutAdjustRows.addView(foldHeading(look.title, true) { showLutAdjust(false) },
            LinearLayout.LayoutParams(match, rowHeight))
        for (field in lutFields) {
            fun write(v: Int) = edited.copy(photoLut = edited.photoLut?.let {
                it.copy(adjustments = field.set(it.adjustments, v - 100))
            })
            val row = SliderRow(field.label, steps = 200, default = 100, centered = true,
                nameWidth = dp(if (sideways) 32 else 78), valueWidth = dp(if (sideways) 44 else 48),
                format = { signed(it - 100) },
                initial = (edited.photoLut?.adjustments?.let(field.get) ?: 0) + 100,
                onMove = { preview(write(it)) }, onStop = { commitLut(write(it)) })
            lutAdjustRows.addView(row.view, LinearLayout.LayoutParams(match, rowHeight))
        }
    }

    private fun resetLutAdjust() {
        if (video) {
            videoLibrary.intensity = 1f
            activity.refreshVideoLook()
            return buildVideoLutAdjust()
        }
        commitLut(edited.copy(photoLut = edited.photoLut?.copy(adjustments = PhotoLutAdjustments())))
        buildLutAdjust()
    }

    /** Stores the LUT adjustments the way the LUT library does; the tone fields go their own way. */
    private fun commitLut(next: JpegOutputSettings) {
        preview(next)
        val look = next.photoLut ?: return
        if (activity.controller.setJpegOutputSettings(activity.jpegOutputSettings().copy(photoLut = look))) {
            activity.photoLuts.nextRequest()
            activity.photoLuts.commit(activity.photoLuts.selected, look)
        } else {
            activity.setStatus("SETTINGS AFTER SAVES")
        }
    }

    // ------------------------------------------------------------------ swipe

    private val hit = Rect()

    private fun View.contains(x: Float, y: Float) =
        isShown && getGlobalVisibleRect(hit) && hit.contains(x.toInt(), y.toInt())

    private fun View?.nearby(x: Float, y: Float, margin: Int): Boolean {
        if (this == null || !isShown || !getGlobalVisibleRect(hit)) return false
        hit.inset(-margin, -margin)
        return hit.contains(x.toInt(), y.toInt())
    }

    /** Touches from the system's bottom gesture strip are the home / back swipe, never ours. */
    private fun inHomeGestureStrip(y: Float): Boolean {
        val decor = activity.window.decorView
        val insets = decor.rootWindowInsets ?: return false
        val bottom = if (android.os.Build.VERSION.SDK_INT >= 30) maxOf(
            insets.getInsets(android.view.WindowInsets.Type.systemGestures()).bottom,
            insets.getInsets(android.view.WindowInsets.Type.mandatorySystemGestures()).bottom,
            insets.getInsets(android.view.WindowInsets.Type.navigationBars()).bottom,
        ) else @Suppress("DEPRECATION") insets.systemWindowInsetBottom
        return y >= decor.height - bottom - dp(HOME_STRIP_MARGIN_DP)
    }

    /**
     * Up on the capture controls opens the panel, down on its header closes it. The shutter and
     * mode dial have their own holds and drags, so never start there. The Photo / Video / Night
     * row only knows taps, and a pull lets go of it before it can switch.
     */
    private val swipe = PanelSwipe(dp(LookPanelSwipe.DISTANCE_DP).toFloat(),
        dp(LookPanelSwipe.CLAIM_DP).toFloat(), from = { event ->
        val x = event.x
        val y = event.y
        if (isOpen) { if (panel.contains(x, y) && y - hit.top < dp(HEADER_DP + 12)) false else null }
        else if (available() && !activity.quickPanelOpen && controls.contains(x, y) &&
            activity.lensPreferences().getBoolean(MainActivity.KEY_PREVIEW_PANEL_SWIPE, true) &&
            !inHomeGestureStrip(y) &&
            intArrayOf(R.id.shutter, R.id.modeButton).none {
                activity.findViewById<View>(it).nearby(x, y, dp(DIAL_MARGIN_DP))
            }) true
        else null
    }, onSwipe = { if (isOpen) close() else open() })

    /** Activity touches, before any view. Returns true when the touch is used up. */
    fun handleTouch(event: MotionEvent, cancelViews: (MotionEvent) -> Unit): Boolean {
        if (event.actionMasked == MotionEvent.ACTION_DOWN) fingerDown = true
        val used = swipe.handle(event, cancelViews)
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) {
            fingerDown = false
            // After the views have seen the release and stored their value.
            main.post { onOrientationChanged() }
        }
        return used
    }

    private companion object {
        const val TAG = "LookPanel"
        const val match = ViewGroup.LayoutParams.MATCH_PARENT
        const val wrap = ViewGroup.LayoutParams.WRAP_CONTENT
        const val HANDLE_W = 32
        const val HANDLE_H = 4
        const val HEADER_DP = 48
        const val DIAL_MARGIN_DP = 8
        const val HOME_STRIP_MARGIN_DP = 16
        const val CARD_W = 92
        const val CARD_NAME = 22
        const val CARD_RADIUS = 12
        const val THUMB_W = 144
        const val THUMB_H = 192
        const val STORE_RETRY_MS = 300L
        /** Time for a preview without the LUT to reach the screen (a few frames at 30 fps). */
        const val LUT_OFF_MS = 200L

        /** Small lattices per LUT id, kept for the process: parsing a big .cube takes far longer. */
        val thumbnails = ConcurrentHashMap<String, LutThumbnail>()
        /** The built-in assist on one S-Log3 pixel, for its card. */
        fun technical709(pixel: Int): Int {
            fun linear(code: Int): Float {
                val x = code / 255f
                return if (x >= 171.2102946929f / 1023f) Math.pow(10.0, ((x * 1023f - 420f) / 261.5f).toDouble()).toFloat() * 0.19f - 0.01f
                else (x * 1023f - 95f) * 0.01125f / (171.2102946929f - 95f)
            }
            val cine = floatArrayOf(linear(pixel shr 16 and 255), linear(pixel shr 8 and 255), linear(pixel and 255))
            var out = 0xff shl 24
            for (row in 0..2) {
                val m = SonyGamut.inverseRow(row)
                val v = (m[0] * cine[0] + m[1] * cine[1] + m[2] * cine[2]).coerceIn(0f, 1f)
                val e = if (v < 0.018f) 4.5f * v else 1.099f * Math.pow(v.toDouble(), 0.45).toFloat() - 0.099f
                out = out or ((e * 255f).roundToInt().coerceIn(0, 255) shl (16 - 8 * row))
            }
            return out
        }

        val worker = Executors.newSingleThreadExecutor { r ->
            Thread({
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }, "LutCards").apply { isDaemon = true }
        }
    }
}
