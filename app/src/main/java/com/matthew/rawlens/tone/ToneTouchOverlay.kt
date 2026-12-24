// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Tone editing on the picture: touch a dark, middle or bright area and drag up to lift it or down
 * to lower it. The area's brightness picks the range once, at touch-down, so the range cannot
 * change under the finger as the picture gets brighter.
 */
@SuppressLint("ViewConstructor")
internal class ToneTouchOverlay(private val activity: MainActivity) : View(activity as Context) {
    lateinit var sampleLuma: (Float, Float, (Float?) -> Unit) -> Unit
    lateinit var valueOf: (ToneZone) -> Float
    var onZone: (ToneZone?) -> Unit = {}
    /** Range, new value, and whether the finger has lifted. */
    var onChange: (ToneZone, Float, Boolean) -> Unit = { _, _, _ -> }

    private val density = resources.displayMetrics.density
    private val slop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
    private val ring = OverlayStyle.stroke(OverlayStyle.ACCENT, OverlayStyle.STROKE_DP, density)
    private val plate = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.panel) }
    private val ink = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = context.getColor(R.color.text_primary)
        textSize = 14f * density
        textAlign = Paint.Align.CENTER
        fontFeatureSettings = "tnum"
    }

    private var touch = 0
    private var zone: ToneZone? = null
    private var startValue = 0f
    private var downX = 0f
    private var downY = 0f
    private var fingerX = 0f
    private var fingerY = 0f
    private var down = false
    private var dragging = false
    private var changed = false
    private var markVisible = false
    private var intro = false
    private val hide = Runnable { markVisible = false; intro = false; onZone(null); invalidate() }

    init { contentDescription = "Picture. Touch a tone and drag up or down; the sliders below do the same" }

    private fun orientation() = ((-activity.controlRotationDegrees.roundToInt() % 360) + 360) % 360

    fun showIntro() {
        removeCallbacks(hide)
        intro = true
        invalidate()
        postDelayed(hide, INTRO_MS)
    }

    fun stop() {
        removeCallbacks(hide)
        touch++
        down = false
        dragging = false
        markVisible = false
        intro = false
        zone = null
        invalidate()
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                removeCallbacks(hide)
                val id = ++touch
                down = true
                dragging = false
                changed = false
                intro = false
                markVisible = true
                zone = null
                downX = event.x; downY = event.y
                fingerX = event.x; fingerY = event.y
                sampleLuma(event.x, event.y) { luma ->
                    if (id != touch) return@sampleLuma
                    // No readable picture: the middle is the safe range to edit.
                    val picked = if (luma == null) ToneZone.MIDTONES else ToneZone.ofDisplayLuma(luma)
                    zone = picked
                    startValue = valueOf(picked)
                    onZone(picked)
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    if (down && dragging) update(false)
                    invalidate()
                }
            }
            // A second finger is a pinch or an accident: keep what is set, stop following.
            MotionEvent.ACTION_POINTER_DOWN -> finish()
            MotionEvent.ACTION_MOVE -> if (down) {
                fingerX = event.x; fingerY = event.y
                if (!dragging) {
                    val up = ToneDrag.up(fingerX - downX, fingerY - downY, orientation())
                    if (abs(up) > slop) {
                        dragging = true
                        // Start from here, so the value does not jump by the slop.
                        downX = fingerX; downY = fingerY
                    }
                }
                if (dragging) update(false)
                invalidate()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> finish()
        }
        return true
    }

    private fun finish() {
        if (!down) return
        if (dragging) update(true)
        down = false
        dragging = false
        removeCallbacks(hide)
        postDelayed(hide, LINGER_MS)
        invalidate()
    }

    private fun update(done: Boolean) {
        val target = zone ?: return
        val old = valueOf(target)
        val next = ToneDrag.value(startValue, ToneDrag.up(fingerX - downX, fingerY - downY, orientation()),
            ToneDrag.FULL_RANGE_DP * density)
        if (next != old) {
            changed = true
            // Zero and the ends are the places worth feeling.
            if (next == 0f || abs(next) == 1f) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
        if (next != old || (done && changed)) onChange(target, next, done)
    }

    override fun onDraw(canvas: Canvas) {
        val rotation = -orientation().toFloat()
        if (intro) label(canvas, "Touch a dark, middle or bright area, drag up or down", width / 2f, height / 2f, rotation, 0f)
        if (!markVisible) return
        canvas.drawCircle(fingerX, fingerY, 28f * density, ring)
        val target = zone ?: return
        val percent = (valueOf(target) * 100f).roundToInt()
        val amount = if (percent > 0) "+$percent" else if (percent < 0) "−${-percent}" else "0"
        label(canvas, "${target.label}  $amount", fingerX, fingerY, rotation, 64f * density)
    }

    /** Pill with [text], [above] the point as the user holds the phone, kept on the picture. */
    private fun label(canvas: Canvas, english: String, x: Float, y: Float, rotation: Float, above: Float) {
        val text = Localization.text(english)
        val upright = rotation % 180f == 0f
        val maxWidth = (if (upright) width else height) - 16f * density
        ink.textSize = 14f * density
        val natural = ink.measureText(text) + 28f * density
        if (natural > maxWidth) ink.textSize *= maxWidth / natural
        val halfW = ink.measureText(text) / 2f + 14f * density * minOf(1f, maxWidth / natural)
        val halfH = 16f * density
        val angle = Math.toRadians(rotation.toDouble())
        val rangeX = (if (upright) halfW else halfH) + 4f * density
        val rangeY = (if (upright) halfH else halfW) + 4f * density
        if (width < rangeX * 2 || height < rangeY * 2) return
        val cx = (x + above * Math.sin(angle).toFloat()).coerceIn(rangeX, width - rangeX)
        val cy = (y - above * Math.cos(angle).toFloat()).coerceIn(rangeY, height - rangeY)
        canvas.save()
        canvas.rotate(rotation, cx, cy)
        canvas.drawRoundRect(cx - halfW, cy - halfH, cx + halfW, cy + halfH, halfH, halfH, plate)
        canvas.drawText(text, cx, cy - (ink.ascent() + ink.descent()) / 2f, ink)
        canvas.restore()
    }

    private companion object {
        const val INTRO_MS = 2500L
        const val LINGER_MS = 900L
    }
}
