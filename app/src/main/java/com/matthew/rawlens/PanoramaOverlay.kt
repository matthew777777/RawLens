// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.util.AttributeSet
import android.view.Gravity
import android.widget.FrameLayout
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Panorama guide over the viewfinder: a fixed ring in the middle, the next
 * shot's dot that moves with the phone, the last shot's frame, a tilt line, a
 * strip of shots taken, and Cancel / Undo / Done. Text and buttons follow the
 * way the phone is held. Only the buttons take touches, and only during a sweep.
 */
internal class PanoramaOverlay @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : FrameLayout(context, attrs) {
    enum class Phase { IDLE, AIM, EXPOSING, SAVING }
    interface Source {
        val guide: PanoramaGuide
        fun attitude(): DoubleArray
    }

    var onCancel: (() -> Unit)? = null
    var onUndo: (() -> Unit)? = null
    var onDone: (() -> Unit)? = null

    private val dp = resources.displayMetrics.density
    private val accent = context.getColor(R.color.accent)
    // No soft shadows here: this view redraws every frame, and a shadow on a shape that moves makes the GPU keep a new
    // blurred mask per frame. The last shot's outline alone took 1 GB in 6 s (lapis, 2026-12-23) and Android killed the
    // app. A wider dark line under the light one keeps the marks legible instead.
    private val ring = OverlayStyle.stroke(OverlayStyle.STROKE, 2f, dp, shadow = false)
    private val thin = OverlayStyle.stroke(OverlayStyle.STROKE_SECONDARY, OverlayStyle.STROKE_THIN_DP, dp, shadow = false)
    private val gold = OverlayStyle.stroke(accent, 3f, dp, shadow = false)
    private val under = OverlayStyle.stroke(OverlayStyle.SHADOW, 4f, dp, shadow = false)
    private val dot = OverlayStyle.fill(0xFFFFFFFF.toInt(), dp)
    private val dotGold = OverlayStyle.fill(accent, dp)
    private val plate = OverlayStyle.fill(0x99000000.toInt(), dp)
    private val text = OverlayStyle.fill(0xFFFFFFFF.toInt(), dp).apply {
        textAlign = android.graphics.Paint.Align.CENTER
        textSize = 14f * dp
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
    private val path = Path()
    private val box = RectF()

    private var source: Source? = null
    private var phase = Phase.IDLE
    private var holdDegrees = 0
    /** Progress of an earlier panorama that is still being stitched. */
    var working: PanoramaJobs.State? = null
        set(value) { field = value; invalidate() }
    private var spoken = ""

    private val cancel = button("Cancel") { onCancel?.invoke() }
    private val undo = button("Undo") { onUndo?.invoke() }
    private val done = button("Done") { onDone?.invoke() }

    init {
        setWillNotDraw(false)
        isClickable = false
        refreshButtons()
    }

    private fun button(label: String, action: () -> Unit) = RotatingTextView(context).also { b ->
        b.text = label
        b.textSize = 13f
        b.gravity = Gravity.CENTER
        b.setTextColor(0xFFFFFFFF.toInt())
        b.typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        b.background = GradientDrawable().apply { setColor(0x99000000.toInt()); cornerRadius = 32 * dp }
        b.setOnClickListener { it.performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK); action() }
        addView(b, LayoutParams((64 * dp).toInt(), (64 * dp).toInt(), Gravity.BOTTOM).apply { bottomMargin = (14 * dp).toInt() })
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        val slots = listOf(cancel, undo, done)
        slots.forEachIndexed { i, v -> v.translationX = (r - l) * (i + 1) / 4f - v.width / 2f }
    }

    fun show(source: Source?, phase: Phase) {
        this.source = source
        this.phase = phase
        refreshButtons()
        invalidate()
    }

    fun setHold(degrees: Int, contentRotation: Float) {
        holdDegrees = degrees
        for (b in listOf(cancel, undo, done)) b.contentRotation = contentRotation
        invalidate()
    }

    private fun refreshButtons() {
        val shots = source?.guide?.count ?: 0
        val calm = phase != Phase.EXPOSING
        cancel.visibility = if (shots > 0) VISIBLE else GONE
        undo.visibility = if (shots > 1) VISIBLE else GONE
        done.visibility = if (shots > 1) VISIBLE else GONE
        for (b in listOf(cancel, undo, done)) { b.isEnabled = calm; b.alpha = if (calm) 1f else 0.4f }
    }

    /** The one line of advice for now, in English. */
    private fun advice(target: Aim?): String {
        val guide = source?.guide
        return when {
            guide == null || guide.count == 0 ->
                if (phase == Phase.EXPOSING) "Hold still" else working?.text ?: "Tap the shutter for the first shot"
            phase == Phase.EXPOSING -> "Hold still"
            guide.count == 1 -> "Aim at any dot. Turn the phone, not your arms"
            target == null -> "Tap Done"
            target.degrees < PanoramaGuide.AIM_DEGREES -> if (phase == Phase.SAVING) "Saving the last shot" else "Hold still"
            abs(target.tilt) > 6 -> "Level the phone"
            else -> "Aim at the dot"
        }
    }

    class Aim(val spot: PanoramaGuide.Spot, val degrees: Double, val tilt: Double)

    private fun aims(): List<Aim> {
        val s = source ?: return emptyList()
        val now = s.attitude()
        val fwd = PanoramaGuide.forward(now)
        return s.guide.targets().map { t ->
            val f = PanoramaGuide.forward(t.attitude)
            // Roll against the target: where the target's screen-up points on this screen.
            val u = V3.mulT(now, doubleArrayOf(t.attitude[1], t.attitude[4], t.attitude[7]))
            Aim(s.guide.project(f, now), V3.angleDegrees(f, fwd), Math.toDegrees(atan2(u[0], u[1])))
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cx = width / 2f
        val cy = height / 2f
        val long = maxOf(width, height).toFloat()
        val s = source
        val active = s != null && s.guide.count > 0
        val aims = if (active) aims() else emptyList()
        val nearest = aims.minByOrNull { it.degrees }
        val on = nearest != null && nearest.degrees < PanoramaGuide.AIM_DEGREES

        if (active && s != null) s.guide.last()?.let { last -> outline(canvas, s, last, cx, cy, long) }

        // centre ring
        canvas.drawCircle(cx, cy, 22 * dp, under)
        canvas.drawCircle(cx, cy, 22 * dp, if (on || phase == Phase.EXPOSING) gold else ring)
        if (phase == Phase.EXPOSING) canvas.drawCircle(cx, cy, 14 * dp, dotGold)

        if (phase != Phase.EXPOSING) for (a in aims) {
            val x = cx + (a.spot.x * long).toFloat()
            val y = cy + (a.spot.y * long).toFloat()
            val mx = width / 2f - 30 * dp
            val my = height / 2f - 100 * dp
            if (!a.spot.behind && abs(x - cx) < mx && abs(y - cy) < my) {
                canvas.drawCircle(x, y, 12 * dp, under)
                canvas.drawCircle(x, y, 12 * dp, if (a === nearest && on) dotGold else dot)
            } else {
                // off screen: an arrow on the edge
                val dx = x - cx
                val dy = y - cy
                val k = min(mx / abs(dx).coerceAtLeast(1f), my / abs(dy).coerceAtLeast(1f))
                arrow(canvas, cx + dx * k, cy + dy * k, atan2(dy, dx))
            }
        }
        // tilt line: matches the ring's level marks when the roll is right
        if (nearest != null && s?.guide?.way != null && phase != Phase.EXPOSING && abs(nearest.tilt) > 2) {
            canvas.save()
            canvas.rotate(nearest.tilt.toFloat() + holdRotation(), cx, cy)
            for (paint in arrayOf(under, thin)) {
                canvas.drawLine(cx - 60 * dp, cy, cx - 28 * dp, cy, paint)
                canvas.drawLine(cx + 28 * dp, cy, cx + 60 * dp, cy, paint)
            }
            canvas.restore()
        }
        words(canvas, advice(nearest), active)
        if (active) postInvalidateOnAnimation()
    }

    private fun holdRotation() = when (holdDegrees) { 90 -> -90f; 180 -> 180f; 270 -> 90f; else -> 0f }

    private fun arrow(canvas: Canvas, x: Float, y: Float, angle: Float) {
        val r = 14 * dp
        canvas.drawCircle(x, y, 20 * dp, plate)
        path.rewind()
        path.moveTo(x + r * cos(angle), y + r * sin(angle))
        for (side in floatArrayOf(2.4f, -2.4f)) path.lineTo(x + r * cos(angle + side), y + r * sin(angle + side))
        path.close()
        canvas.drawPath(path, dot)
    }

    /** Border of the last shot, so the overlap is visible. */
    private fun outline(canvas: Canvas, s: Source, shot: DoubleArray, cx: Float, cy: Float, long: Float) {
        val now = s.attitude()
        val hx = width / 2.0 / long
        val hy = height / 2.0 / long
        val f = s.guide.focal
        val corners = arrayOf(-hx to -hy, hx to -hy, hx to hy, -hx to hy).map { (x, y) ->
            s.guide.project(V3.mul(shot, doubleArrayOf(x / f, -y / f, -1.0)), now)
        }
        if (corners.any { it.behind }) return
        // Four lines, not one path: a path this large is rasterised on the CPU every frame.
        for (paint in arrayOf(under, thin)) for (i in 0 until 4) {
            val a = corners[i]
            val b = corners[(i + 1) % 4]
            canvas.drawLine(cx + (a.x * long).toFloat(), cy + (a.y * long).toFloat(),
                cx + (b.x * long).toFloat(), cy + (b.y * long).toFloat(), paint)
        }
    }

    /** Advice and the shot counter, at the top as the phone is held. */
    private fun words(canvas: Canvas, english: String, active: Boolean) {
        val rot = holdRotation()
        val side = rot == 90f || rot == -90f
        val w = if (side) height.toFloat() else width.toFloat()
        val h = if (side) width.toFloat() else height.toFloat()
        canvas.save()
        canvas.rotate(rot, width / 2f, height / 2f)
        canvas.translate(width / 2f - w / 2, height / 2f - h / 2)
        val shown = Localization.text(english)
        val room = w - 48 * dp
        val tw = min(text.measureText(shown), room)
        val top = 16 * dp
        box.set(w / 2 - tw / 2 - 14 * dp, top, w / 2 + tw / 2 + 14 * dp, top + 32 * dp)
        canvas.drawRoundRect(box, 16 * dp, 16 * dp, plate)
        val scale = text.textScaleX
        if (text.measureText(shown) > room) text.textScaleX = scale * room / text.measureText(shown)
        canvas.drawText(shown, w / 2, top + 21 * dp, text)
        text.textScaleX = scale
        val guide = source?.guide
        if (active && guide != null) strip(canvas, guide, w / 2, top + 44 * dp)
        canvas.restore()
        if (english != spoken) { spoken = english; contentDescription = shown }
    }

    /** One small frame per shot plus an empty one for the next, laid out like the sweep. */
    private fun strip(canvas: Canvas, guide: PanoramaGuide, cx: Float, top: Float) {
        val way = guide.way
        val n = guide.count + if (way != null && !guide.isFull) 1 else 0
        val portrait = holdDegrees == 0 || holdDegrees == 180
        val fw = (if (portrait) 12 else 16) * dp
        val fh = (if (portrait) 16 else 12) * dp
        val vertical = way == PanoramaGuide.Way.UP || way == PanoramaGuide.Way.DOWN
        val pitch = (if (vertical) fh else fw) * 0.75f
        val back = way == PanoramaGuide.Way.LEFT || way == PanoramaGuide.Way.UP
        for (i in 0 until n) {
            val k = if (back) n - 1 - i else i
            val x = if (vertical) cx - fw / 2 else cx + (k - (n - 1) / 2f) * pitch - fw / 2
            val y = if (vertical) top + k * pitch else top
            box.set(x, y, x + fw, y + fh)
            canvas.drawRoundRect(box, 2 * dp, 2 * dp, if (i < guide.count) gold1 else thin)
        }
        if (way != null) canvas.drawText("${guide.spanDegrees()}°", cx, top + (if (vertical) (n - 1) * pitch else 0f) + fh + 18 * dp, text)
    }
    private val gold1 = OverlayStyle.stroke(accent, 1.5f, dp, shadow = false)

    /** Taps on the picture must not move focus or exposure while a sweep is locked. */
    override fun onTouchEvent(event: android.view.MotionEvent): Boolean = (source?.guide?.count ?: 0) > 0 || phase == Phase.EXPOSING
}
