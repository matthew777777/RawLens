// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.os.SystemClock
import android.util.AttributeSet
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.animation.PathInterpolator
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView

/** One choice in a HUD cell's option strip. */
internal class HudOption(val label: String, val selected: Boolean, val apply: () -> Unit)

/** The cells of the HUD, in reading order. */
internal enum class HudSlot(val title: String) {
    MODE("FORMAT"), SIZE("SIZE"), FPS("FPS"), CODEC("CODEC"), LOOK("LOOK"), CROP("FRAME")
}

/** Assist tools of the rail, in reading order. */
internal enum class HudTool(val caption: String, val icon: Int, val description: String) {
    PEAKING("PEAK", R.drawable.ic_tool_peaking, "Focus peaking"),
    EXPOSURE("ZEBRA", R.drawable.ic_tool_zebra, "Exposure assist"),
    SCOPE("SCOPE", R.drawable.ic_tool_scope, "Scope"),
    GRID("GRID", R.drawable.ic_grid, "Guide lines"),
    LEVEL("LEVEL", R.drawable.ic_tool_level, "Level"),
    STAB("STAB", R.drawable.ic_tool_stab, "Stabilized copy"),
    TIMER("TIMER", R.drawable.ic_tool_timer, "Self-timer"),
}

/** Icon over a caption, gold while on. The content turns with the phone, the touch area stays. */
internal class HudToolView(context: Context, val tool: HudTool) : View(context), RotatingContent {
    override var contentRotation = 0f
        set(value) { if (field != value) { field = value; invalidate() } }
    private val density = resources.displayMetrics.density
    private val icon = context.getDrawable(tool.icon)!!.mutate()
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        textAlign = Paint.Align.CENTER
        letterSpacing = 0.06f
        textSize = 9f * density
    }
    private var caption = tool.caption

    init {
        isClickable = true
        isFocusable = true
        background = android.graphics.drawable.RippleDrawable(android.content.res.ColorStateList.valueOf(
            context.getColor(R.color.accent_soft)), null, GradientDrawable().apply { cornerRadius = 12f * density; setColor(-1) })
    }

    fun set(on: Boolean, enabled: Boolean, caption: String = tool.caption) {
        if (contentDescription != null && isSelected == on && isEnabled == enabled && this.caption == caption) return
        this.caption = caption
        isSelected = on
        isEnabled = enabled
        alpha = if (enabled) 1f else 0.4f
        contentDescription = "${tool.description} ${if (!on) "off" else if (caption != tool.caption) caption.lowercase() else "on"}"
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val color = context.getColor(if (isSelected) R.color.accent else R.color.text_primary)
        canvas.save()
        canvas.rotate(contentRotation, width / 2f, height / 2f)
        val half = (11f * density).toInt()
        val cx = width / 2
        val cy = height / 2 - (6f * density).toInt()
        icon.setTint(color)
        icon.setBounds(cx - half, cy - half, cx + half, cy + half)
        icon.draw(canvas)
        text.color = if (isSelected) color else context.getColor(R.color.text_secondary)
        canvas.drawTranslated(caption, width / 2f, height / 2f + 17f * density, text, width - 2f * density)
        canvas.restore()
    }
}

/** Shadow for readouts that lie straight on the picture. */
private fun Paint.hudShadow(on: Boolean, density: Float) {
    if (on) setShadowLayer(2.5f * density, 0f, 0.5f * density, 0xE6000000.toInt()) else clearShadowLayer()
}

/** Value over a small caption. The value shrinks to fit, so a cell never wraps or cuts text. */
internal class HudCellView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val scaled = density * resources.configuration.fontScale.coerceAtMost(1.15f)
    private val valuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        textAlign = Paint.Align.CENTER
        fontFeatureSettings = "tnum"
    }
    private val captionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        textAlign = Paint.Align.CENTER
        letterSpacing = 0.08f
        textSize = 9f * scaled
        color = context.getColor(R.color.text_secondary)
    }
    private val markPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.accent) }

    /** No bar behind the cell: white captions and a tight shadow keep it readable on any picture. */
    var overPicture = false
        set(value) {
            if (field == value) return
            field = value
            valuePaint.hudShadow(value, density)
            captionPaint.hudShadow(value, density)
            captionPaint.color = context.getColor(if (value) R.color.text_primary else R.color.text_secondary)
            invalidate()
        }
    private val normalColor = context.getColor(R.color.text_primary)
    private val accentColor = context.getColor(R.color.accent)

    var caption = ""
        private set
    var value = ""
        private set
    var tint = 0
        private set
    val warning get() = tint != 0

    /** [color] 0 = the normal text colour. */
    fun set(value: String, caption: String, color: Int = 0) {
        if (this.value == value && this.caption == caption && tint == color) return
        this.value = value
        this.caption = caption
        tint = color
        contentDescription = "${caption.lowercase()} $value"
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val cx = width / 2f
        val room = width - 6f * density
        valuePaint.textSize = 15f * scaled
        val length = valuePaint.measureText(value)
        if (length > room) valuePaint.textSize *= room / length
        valuePaint.color = if (isSelected) accentColor else if (tint != 0) tint else normalColor
        canvas.drawText(value, cx, height / 2f + 1f * density, valuePaint)
        canvas.drawTranslated(caption, cx, height / 2f + 14f * density, captionPaint, room)
        // The open cell is marked by shape as well as by colour.
        if (isSelected) canvas.drawRoundRect(cx - 9f * density, height - 3f * density, cx + 9f * density,
            height - 1f * density, density, density, markPaint)
    }

    override fun drawableStateChanged() {
        super.drawableStateChanged()
        val scale = if (isPressed) 0.96f else 1f
        if (scaleX != scale) animate().scaleX(scale).scaleY(scale).setDuration(90L).start()
    }
}

/**
 * Stereo peak meter: -48..0 dBFS, quiet sand up to -12, amber above, red at clipping, with a
 * held peak tick per channel. Scale marks at -36, -24 and -12.
 */
internal class HudAudioMeterView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val track = Paint().apply { color = 0x33FFFFFF }
    private val fill = Paint()
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        textSize = 9f * density
        letterSpacing = 0.08f
        color = context.getColor(R.color.text_secondary)
    }
    private val calm = context.getColor(R.color.accent)
    private val hot = 0xFFFFA23A.toInt()
    private val clip = context.getColor(R.color.record)
    private val level = floatArrayOf(AudioPcmRecorder.METER_MIN_DB, AudioPcmRecorder.METER_MIN_DB)
    private val peak = level.copyOf()
    private val peakAt = LongArray(2)
    private var soundOn = true

    var overPicture = false
        set(value) {
            if (field == value) return
            field = value
            text.hudShadow(value, density)
            // A light track would vanish on a bright sky.
            track.color = if (value) 0x80000000.toInt() else 0x33FFFFFF
            invalidate()
        }
    private val quiet get() = context.getColor(if (overPicture) R.color.text_primary else R.color.text_secondary)

    fun setSound(on: Boolean) {
        if (soundOn == on && contentDescription != null) return
        soundOn = on
        contentDescription = if (on) "Sound on. Tap to record without sound" else "Sound off. Tap to record sound"
        invalidate()
    }

    /** Null = no live signal (no take running). */
    fun update(db: FloatArray?) {
        val now = SystemClock.elapsedRealtime()
        var changed = false
        for (i in 0..1) {
            val input = db?.getOrNull(i) ?: AudioPcmRecorder.METER_MIN_DB
            // Instant attack, steady release, so a short peak is still seen.
            val shown = if (db == null) input else maxOf(input, level[i] - 2.5f)
            if (shown != level[i]) { level[i] = shown; changed = true }
            if (db == null || input >= peak[i] || now - peakAt[i] > PEAK_HOLD_MS) {
                if (peak[i] != input) changed = true
                peak[i] = input
                peakAt[i] = now
            }
        }
        if (changed) invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val left = 6f * density
        val right = width - 6f * density
        val length = (right - left).coerceAtLeast(1f)
        val caption = if (soundOn) "AUDIO" else "MUTED"
        text.color = if (soundOn) quiet else hot
        canvas.drawTranslated(caption, left, height / 2f + 14f * density, text, length * 0.6f)
        val clipped = maxOf(peak[0], peak[1])
        if (soundOn && clipped > VideoHudModel.METER_FLOOR_DB) {
            val reading = if (clipped >= VideoHudModel.METER_CLIP_DB) "CLIP" else "${clipped.toInt()} dB"
            text.color = if (clipped >= VideoHudModel.METER_CLIP_DB) clip else quiet
            val shownReading = Localization.text(reading)
            canvas.drawText(shownReading, right - text.measureText(shownReading), height / 2f + 14f * density, text)
        }
        val bar = 4f * density
        val hotX = left + length * VideoHudModel.meterFraction(VideoHudModel.METER_HOT_DB)
        for (i in 0..1) {
            val top = height / 2f - 10f * density + i * 7f * density
            canvas.drawRect(left, top, right, top + bar, track)
            if (!soundOn) continue
            val x = left + length * VideoHudModel.meterFraction(level[i])
            fill.color = calm
            canvas.drawRect(left, top, minOf(x, hotX), top + bar, fill)
            if (x > hotX) { fill.color = hot; canvas.drawRect(hotX, top, x, top + bar, fill) }
            if (peak[i] > VideoHudModel.METER_FLOOR_DB) {
                val at = left + length * VideoHudModel.meterFraction(peak[i])
                fill.color = if (peak[i] >= VideoHudModel.METER_CLIP_DB) clip else context.getColor(R.color.text_primary)
                canvas.drawRect((at - 2f * density).coerceAtLeast(left), top, at, top + bar, fill)
            }
        }
        fill.color = 0xFF000000.toInt()
        for (mark in floatArrayOf(-36f, -24f, -12f)) {
            val x = left + length * VideoHudModel.meterFraction(mark)
            canvas.drawRect(x, height / 2f - 10f * density, x + density, height / 2f + density, fill)
        }
    }

    private companion object { const val PEAK_HOLD_MS = 1_500L }
}

/**
 * Record button core: a red disc that becomes a red stop square while rolling. The change is
 * interruptible: it always starts from the shape on screen.
 */
internal class RecordCoreDrawable(context: Context) : Drawable() {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.record) }
    private var rolling = 0f
    private var pressed = false
    private var animator: ValueAnimator? = null

    fun setRolling(on: Boolean, animate: Boolean) {
        val target = if (on) 1f else 0f
        animator?.cancel()
        if (!animate || !ValueAnimator.areAnimatorsEnabled()) { rolling = target; invalidateSelf(); return }
        animator = ValueAnimator.ofFloat(rolling, target).apply {
            duration = 220L
            interpolator = PathInterpolator(0.2f, 0f, 0f, 1f)
            addUpdateListener { rolling = it.animatedValue as Float; invalidateSelf() }
            start()
        }
    }

    override fun isStateful() = true
    override fun onStateChange(state: IntArray): Boolean {
        val now = state.contains(android.R.attr.state_pressed)
        if (now == pressed) return false
        pressed = now
        invalidateSelf()
        return true
    }

    override fun draw(canvas: Canvas) {
        val size = minOf(bounds.width(), bounds.height()).toFloat()
        val half = size / 2f * (1f - 0.54f * rolling) * (if (pressed) 0.94f else 1f)
        val radius = half * (1f - 0.72f * rolling)
        val cx = bounds.exactCenterX()
        val cy = bounds.exactCenterY()
        canvas.drawRoundRect(cx - half, cy - half, cx + half, cy + half, radius, radius, paint)
    }

    override fun setAlpha(alpha: Int) { paint.alpha = alpha }
    override fun setColorFilter(filter: ColorFilter?) { paint.colorFilter = filter }
    @Deprecated("Deprecated in Java") override fun getOpacity() = PixelFormat.TRANSLUCENT
}

/**
 * The video HUD, shared by Encoded and RAW video. Format cells and timecode along the user's
 * top edge, sound / health / media / battery along the bottom edge. The whole layout turns
 * with the phone (the activity stays portrait), and on a 16:9 landscape frame both bars lie
 * in the dark bands the crop leaves, so they cover no recorded picture. Open Gate has no such
 * bands: there the bars lose their background and the locked format cells hide during a take.
 * Upright only the top bar shows, drawn the same way for every frame shape.
 *
 * Empty areas take no touches: focus and metering taps reach the viewfinder below.
 */
internal class VideoHudView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    FrameLayout(context, attrs) {

    /** Options for a cell, asked for when it opens. Empty = the cell runs its own action. */
    var optionsFor: (HudSlot) -> List<HudOption> = { emptyList() }
    /** The option strip opened or closed. */
    var onStripChanged: (Boolean) -> Unit = {}

    private val density = resources.displayMetrics.density
    private val cells = HudSlot.entries.associateWith { slot ->
        HudCellView(context).apply {
            background = ripple()
            setOnClickListener { toggleStrip(slot) }
        }
    }
    val timecode = TextView(context).apply {
        gravity = Gravity.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        fontFeatureSettings = "tnum"
        setTextSize(android.util.TypedValue.COMPLEX_UNIT_DIP, 20f)
        setTextColor(context.getColor(R.color.text_primary))
        includeFontPadding = false
        maxLines = 1
        setPadding(px(12), 0, px(12), 0)
        text = "00:00:00:00"
        // Read on request only; announcing a running clock would never stop.
        accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_NONE
    }
    private val timecodeBox = FrameLayout(context).apply {
        addView(timecode, LayoutParams(-2, px(32), Gravity.CENTER))
        isClickable = true
        isFocusable = true
        setOnClickListener { setClean(!clean) }
    }
    /** Upright there is no bottom bar, so trouble during a take is named under the clock. */
    private val alert = TextView(context).apply {
        gravity = Gravity.CENTER
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setTextSize(android.util.TypedValue.COMPLEX_UNIT_DIP, 9f)
        includeFontPadding = false
        maxLines = 1
        visibility = GONE
        setShadowLayer(2.5f * density, 0f, 0.5f * density, 0xE6000000.toInt())
    }
    private val plate = GradientDrawable().apply { cornerRadius = 10f * density }
    private val leftCells = LinearLayout(context)
    private val rightCells = LinearLayout(context)
    private val topRow = LinearLayout(context)
    private val strip = LinearLayout(context).apply {
        visibility = GONE
        setPadding(px(4), px(4), px(4), px(4))
        background = GradientDrawable().apply {
            cornerRadius = 14f * density
            setColor(0xF2121417.toInt())
            setStroke(px(1), context.getColor(R.color.outline))
        }
    }
    private val topShade = GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xA6000000.toInt(), 0x66000000, 0))
    private val bottomShade = GradientDrawable(GradientDrawable.Orientation.BOTTOM_TOP, intArrayOf(0xA6000000.toInt(), 0x66000000, 0))
    private val topBlock = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        background = topShade
    }
    val meter = HudAudioMeterView(context).apply { background = ripple() }
    val health = HudCellView(context)
    val media = HudCellView(context)
    val battery = HudCellView(context)
    private val bottomRow = LinearLayout(context).apply {
        background = bottomShade
    }

    private var openGate = false
    private var overPicture = false
    private var upright = false
    private var recording = false
    private var clean = false
    private var openSlot: HudSlot? = null
    private var anchorMs = 0L
    private var anchorAt = 0L
    private var fps = 30
    private var levels: () -> FloatArray? = { null }
    private val closeLater = Runnable { closeStrip() }

    /** Clock and meters run at 10 Hz during a take only; everything else follows the slow HUD tick. */
    private val fastTick = object : Runnable {
        override fun run() {
            if (!recording || !isShown) return
            showTime(anchorMs + SystemClock.elapsedRealtime() - anchorAt)
            meter.update(levels())
            postDelayed(this, FAST_TICK_MS)
        }
    }

    init {
        clipChildren = false
        timecodeBox.addView(alert, LayoutParams(-1, px(12), Gravity.BOTTOM))
        timecode.background = plate
        plate.setColor(0)
        topBlock.addView(topRow, LinearLayout.LayoutParams(-1, -2))
        topBlock.addView(strip, LinearLayout.LayoutParams(-1, -2).apply { setMargins(px(8), px(4), px(8), 0) })
        addView(topBlock, LayoutParams(-1, -2, Gravity.TOP))
        bottomRow.addView(meter, LinearLayout.LayoutParams(0, -1, 2.2f))
        for (cell in listOf(health, media, battery)) bottomRow.addView(cell, LinearLayout.LayoutParams(0, -1, 1f))
        addView(bottomRow, LayoutParams(-1, px(BAR_DP), Gravity.BOTTOM))
        arrange()
        describeClock()
    }

    private fun px(dp: Int) = (dp * density + 0.5f).toInt()

    private fun ripple(): Drawable = android.graphics.drawable.RippleDrawable(
        android.content.res.ColorStateList.valueOf(context.getColor(R.color.accent_soft)), null,
        GradientDrawable().apply { cornerRadius = 12f * density; setColor(-1) })

    /** Height the bars take at the user's top edge; status messages sit below it. */
    val topHeightPx: Int get() = px(BAR_DP)

    /** One row: three cells, the clock, three cells. */
    private fun arrange() {
        val slots = HudSlot.entries.map { cells.getValue(it) }
        slots.take(3).forEach { leftCells.addView(it, LinearLayout.LayoutParams(0, px(BAR_DP), 1f)) }
        slots.drop(3).forEach { rightCells.addView(it, LinearLayout.LayoutParams(0, px(BAR_DP), 1f)) }
        topRow.addView(leftCells, LinearLayout.LayoutParams(0, px(BAR_DP), 1f))
        topRow.addView(timecodeBox, LinearLayout.LayoutParams(px(156), px(BAR_DP)))
        topRow.addView(rightCells, LinearLayout.LayoutParams(0, px(BAR_DP), 1f))
    }

    fun setCell(slot: HudSlot, value: String?, color: Int = 0) {
        val cell = cells.getValue(slot)
        cell.visibility = if (value == null) GONE else VISIBLE
        if (value != null) cell.set(value, slot.title, color)
    }

    fun setRecording(on: Boolean, levels: () -> FloatArray?) {
        this.levels = levels
        if (on == recording) return
        recording = on
        closeStrip()
        plate.setColor(if (on) context.getColor(R.color.record) else 0)
        timecode.setTextColor(if (on) -1 else context.getColor(R.color.text_primary))
        // The file format is fixed while rolling.
        for (cell in cells.values) { cell.isEnabled = !on; cell.alpha = if (on) 0.45f else 1f }
        applyClean()
        removeCallbacks(fastTick)
        if (on) {
            // Trouble of the last take must not greet the new one.
            health.set("0", "DROPPED")
            anchorMs = 0L
            anchorAt = SystemClock.elapsedRealtime()
            post(fastTick)
        } else {
            meter.update(null)
            showTime(0L)
        }
        refreshAlert()
        describeClock()
    }

    /** True take position from the recorder; the clock runs on from here between updates. */
    fun syncClock(elapsedMs: Long, fps: Int) {
        this.fps = fps
        anchorMs = elapsedMs
        anchorAt = SystemClock.elapsedRealtime()
        // The fast tick stops while the HUD is hidden (preview asleep): pick it up again.
        if (recording) { removeCallbacks(fastTick); post(fastTick) } else showTime(elapsedMs)
    }

    private fun showTime(elapsedMs: Long) {
        val value = VideoHudModel.timecode(elapsedMs, fps)
        if (timecode.text.toString() != value) timecode.text = value
    }

    private fun describeClock() {
        timecodeBox.contentDescription =
            (if (recording) "Recording. " else "Timecode. ") + if (clean) "Tap to show all video controls" else "Tap to hide video controls"
    }

    private fun setClean(on: Boolean) {
        clean = on
        closeStrip()
        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        applyClean()
        describeClock()
        onStripChanged(false)
    }

    /** Phone upright: the top bar alone, with a narrower clock so the six cells keep their room. */
    fun setUpright(on: Boolean) {
        if (upright == on) return
        upright = on
        closeStrip()
        timecode.setTextSize(android.util.TypedValue.COMPLEX_UNIT_DIP, if (on) 16f else 20f)
        val side = px(if (on) 6 else 12)
        timecode.setPadding(side, 0, side, 0)
        timecode.layoutParams = timecode.layoutParams.apply { height = px(if (on) 26 else 32) }
        timecodeBox.layoutParams = timecodeBox.layoutParams.apply { width = px(if (on) 100 else 156) }
        applyBackground()
        refreshAlert()
    }

    /** Upright, a take in trouble shows its [health] under the clock; a healthy one shows nothing. */
    fun refreshAlert() {
        val show = upright && recording && health.warning
        alert.visibility = if (show) VISIBLE else GONE
        timecode.translationY = if (show) -px(6).toFloat() else 0f
        if (!show) return
        val text = "${health.value} ${health.caption}"
        if (alert.text.toString() != text) alert.text = text
        alert.setTextColor(health.tint)
    }

    /** Open Gate: the picture reaches under both bars, so only the readouts themselves are drawn. */
    fun setOverPicture(on: Boolean) {
        if (openGate == on) return
        openGate = on
        applyBackground()
    }

    private fun applyBackground() {
        // Upright every frame reaches under the bar, so it is drawn like Open Gate: no band.
        val on = openGate || upright
        overPicture = on
        topBlock.background = if (on) null else topShade
        bottomRow.background = if (on) null else bottomShade
        for (cell in cells.values + listOf(health, media, battery)) cell.overPicture = on
        meter.overPicture = on
        if (on) timecode.setShadowLayer(2.5f * density, 0f, 0.5f * density, 0xE6000000.toInt())
        else timecode.setShadowLayer(0f, 0f, 0f, 0)
        applyClean()
    }

    private fun applyClean() {
        val shown = if (clean) INVISIBLE else VISIBLE
        // The format is locked during a take; over an open gate picture it only covers the shot.
        val format = if (clean || overPicture && recording) INVISIBLE else VISIBLE
        leftCells.visibility = format
        rightCells.visibility = format
        bottomRow.visibility = if (upright) GONE else shown
    }

    /** Keeps the bars off an open ruler and the bottom bar off the scope. */
    fun setInsets(floating: VideoHudModel.Insets, scope: Pair<Int, Int>) {
        setPadding(floating.left, floating.top, floating.right, floating.bottom)
        bottomRow.setPadding(scope.first, 0, scope.second, 0)
    }

    fun toggleStrip(slot: HudSlot) {
        if (openSlot == slot) { closeStrip(); return }
        closeStrip()
        val options = optionsFor(slot)
        if (options.isEmpty()) return
        openSlot = slot
        cells.getValue(slot).isSelected = true
        strip.removeAllViews()
        for (option in options) strip.addView(chip(option), LinearLayout.LayoutParams(0, px(44), 1f))
        strip.alpha = 0f
        strip.translationY = -4f * density
        strip.visibility = VISIBLE
        strip.animate().alpha(1f).translationY(0f).setDuration(140L).start()
        postDelayed(closeLater, STRIP_TIMEOUT_MS)
        onStripChanged(true)
    }

    private fun chip(option: HudOption) = TextView(context).apply {
        text = option.label
        gravity = Gravity.CENTER
        maxLines = 1
        setAutoSizeTextTypeUniformWithConfiguration(8, 14, 1, android.util.TypedValue.COMPLEX_UNIT_DIP)
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setPadding(px(4), px(10), px(4), px(10))
        isSelected = option.selected
        setTextColor(context.getColor(if (option.selected) R.color.accent_dark else R.color.text_primary))
        background = if (option.selected) GradientDrawable().apply {
            cornerRadius = 10f * density
            setColor(context.getColor(R.color.accent))
        } else ripple()
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            closeStrip()
            if (!option.selected) option.apply()
        }
    }

    fun closeStrip() {
        removeCallbacks(closeLater)
        val slot = openSlot ?: return
        openSlot = null
        cells.getValue(slot).isSelected = false
        strip.animate().cancel()
        strip.visibility = GONE
        onStripChanged(false)
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(fastTick)
        removeCallbacks(closeLater)
        super.onDetachedFromWindow()
    }

    companion object {
        const val BAR_DP = 48
        private const val FAST_TICK_MS = 100L
        private const val STRIP_TIMEOUT_MS = 6_000L
    }
}
