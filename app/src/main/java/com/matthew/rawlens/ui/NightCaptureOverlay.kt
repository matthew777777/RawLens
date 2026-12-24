// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.ceil

/**
 * Night capture feedback over the viewfinder: dims the preview, shows
 * "HOLD STILL" with an mm:ss countdown, a level line whose dot drifts with
 * the gyro rate (centred = steady), and a progress ring around the shutter.
 * Touch passes through; the view only draws.
 */
class NightCaptureOverlay @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {
    private val density = resources.displayMetrics.density
    private val accent = context.getColor(R.color.accent)
    private val dimPaint = Paint().apply { color = Color.argb(150, 0, 0, 0) }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE; textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        textSize = 13f * density; letterSpacing = 0.18f
    }
    private val timePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent; textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        textSize = 40f * density
    }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(170, 255, 255, 255); strokeWidth = 1.5f * density
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = accent }
    private val dotRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = accent; style = Paint.Style.STROKE; strokeWidth = 1.5f * density
    }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE; style = Paint.Style.STROKE; strokeWidth = 4f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val ringRect = RectF()

    private var animator: ValueAnimator? = null
    private var startMs = 0L
    private var durationMs = 1L
    private var progress = 0f
    private var shutterView: View? = null
    /** Gyro rate supplier (rad/s); the dot offset follows it, sign alternates for a lively wobble. */
    var shakeSource: (() -> Float)? = null
    private var smoothShake = 0f
    private var wobbleSign = 1f
    var onFinished: (() -> Unit)? = null

    fun start(totalMs: Long, shutter: View) {
        stop(notify = false)
        shutterView = shutter
        startMs = SystemClock.elapsedRealtime()
        durationMs = totalMs.coerceAtLeast(300L)
        progress = 0f
        smoothShake = 0f
        visibility = VISIBLE
        alpha = 0f
        animate().alpha(1f).setDuration(160L).start()
        animator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = durationMs
            interpolator = LinearInterpolator()
            addUpdateListener { progress = it.animatedValue as Float; invalidate() }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    if (animator === animation) stop(notify = true)
                }
            })
            start()
        }
    }

    fun stop(notify: Boolean = false) {
        val running = animator
        animator = null
        running?.cancel()
        if (visibility == VISIBLE) {
            animate().alpha(0f).setDuration(200L).withEndAction { visibility = GONE }.start()
        }
        if (notify) onFinished?.invoke()
    }

    val isRunning: Boolean get() = animator != null

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), dimPaint)
        val cx = width / 2f
        val cy = height * 0.42f
        val remainingMs = (durationMs * (1f - progress)).toLong()
        val seconds = ceil(remainingMs / 1000.0).toInt()
        canvas.drawTranslated("HOLD STILL", cx, cy - 44f * density, labelPaint, width - 32f * density)
        canvas.drawText(String.format(java.util.Locale.US, "%02d:%02d", seconds / 60, seconds % 60),
            cx, cy, timePaint)
        // Level line + shake dot.
        val lineY = cy + 48f * density
        val half = 56f * density
        canvas.drawLine(cx - half, lineY, cx - 14f * density, lineY, linePaint)
        canvas.drawLine(cx + 14f * density, lineY, cx + half, lineY, linePaint)
        val shake = shakeSource?.invoke() ?: 0f
        smoothShake += 0.25f * (shake - smoothShake)
        if (shake > smoothShake * 1.4f) wobbleSign = -wobbleSign
        val offset = (smoothShake / 0.25f).coerceIn(0f, 1f) * (half - 10f * density) * wobbleSign
        canvas.drawCircle(cx + offset, lineY, 11f * density, dotRingPaint)
        canvas.drawCircle(cx + offset, lineY, 7f * density, dotPaint)
        // Progress ring around the shutter.
        shutterView?.takeIf { it.isAttachedToWindow }?.let { shutter ->
            val mine = IntArray(2).also(::getLocationInWindow)
            val other = IntArray(2).also(shutter::getLocationInWindow)
            val sx = other[0] - mine[0] + shutter.width / 2f
            val sy = other[1] - mine[1] + shutter.height / 2f
            val r = maxOf(shutter.width, shutter.height) / 2f + 10f * density
            ringRect.set(sx - r, sy - r, sx + r, sy + r)
            canvas.drawArc(ringRect, -90f, 360f * progress, false, ringPaint)
        }
    }
}
