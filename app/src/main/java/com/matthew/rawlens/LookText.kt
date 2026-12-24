// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.annotation.SuppressLint
import android.graphics.Canvas
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.text.TextPaint
import android.text.TextUtils
import android.util.AttributeSet
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * Text of the look panel. Upright it is a plain TextView; with the phone turned the view stays
 * where it is and the text turns around its own centre, refitted to the room it then has.
 */
internal class LookText @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    TextView(context, attrs), RotatingContent {
    override var contentRotation = 0f
        set(value) {
            if (field == value) return
            field = value
            requestLayout()
            invalidate()
        }

    /** Width of a wrapping view while the phone is on its side; 0 = as wide as the upright text. */
    var sidewaysWidth = 0

    /** A wide row with its text at the start: the turned text stays in this much of it. 0 = centred. */
    var startRoom = 0
    var turnedLines = 1
    var turnedInset = (4f * resources.displayMetrics.density).toInt()

    private val turn get() = ((contentRotation.roundToInt() % 360) + 360) % 360

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
        if (sidewaysWidth > 0 && turn % 180 == 90 && MeasureSpec.getMode(widthMeasureSpec) != MeasureSpec.EXACTLY)
            setMeasuredDimension(sidewaysWidth, measuredHeight)
    }

    override fun onDraw(canvas: Canvas) {
        if (turn == 0) return super.onDraw(canvas)
        val left = if (startRoom > 0) paddingLeft else 0
        val box = if (startRoom > 0) minOf(startRoom, width - left) else width
        val sideways = turn % 180 == 90
        val room = ((if (sideways) height else box) - 2 * turnedInset).toFloat()
        val depth = ((if (sideways) box else height) - 2 * turnedInset).toFloat()
        if (room < 1f || depth < 1f) return
        val ink = TextPaint(paint).apply { color = currentTextColor }
        val label = Localization.styled(text)
        val shown = if (ellipsize == null) label else TextUtils.ellipsize(label, ink, room, TextUtils.TruncateAt.END)
        // Smaller letters rather than a word broken in two.
        val longest = shown.split(' ', '\n').maxOf { ink.measureText(it) }
        if (longest > room) ink.textSize *= room / longest * 0.98f
        val cx = left + box / 2f
        val cy = height / 2f
        canvas.save()
        canvas.rotate(contentRotation, cx, cy)
        drawFittedText(canvas, shown, ink, cx, cy, room, depth, turnedLines)
        canvas.restore()
    }
}

/** Shrinks slightly while pressed. A new touch takes over a running animation. */
@SuppressLint("ClickableViewAccessibility")
internal fun <T : View> T.pressable(): T = apply {
    setOnTouchListener { view, event ->
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> view.animate().scaleX(0.96f).scaleY(0.96f).setDuration(80L).start()
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL ->
                view.animate().scaleX(1f).scaleY(1f).setDuration(120L).start()
        }
        false
    }
}

/** Panel tab: the open one is bold with a bar under it as the phone is held, not just another colour. */
internal fun TextView.stylePanelTab(selected: Boolean, degrees: Int) {
    fun dp(value: Int) = (value * resources.displayMetrics.density + 0.5f).toInt()
    isSelected = selected
    setTextColor(context.getColor(if (selected) R.color.text_primary else R.color.text_secondary))
    typeface = Typeface.create("sans-serif-medium", if (selected) Typeface.BOLD else Typeface.NORMAL)
    background = if (!selected) null else LayerDrawable(arrayOf(GradientDrawable().apply {
        cornerRadius = dp(1).toFloat()
        setColor(context.getColor(R.color.accent))
    })).apply {
        // Right under the word as it is read: a tab is much wider than a turned word is thick,
        // so in landscape the bar keeps its distance from the middle, not from the tab's edge.
        if (degrees % 180 == 90) {
            val shift = 2 * dp(14)
            setLayerGravity(0, Gravity.CENTER)
            setLayerSize(0, dp(3), dp(24))
            setLayerInset(0, if (degrees == 90) shift else 0, 0, if (degrees == 270) shift else 0, 0)
        } else {
            setLayerGravity(0, (if (degrees == 180) Gravity.TOP else Gravity.BOTTOM) or Gravity.CENTER_HORIZONTAL)
            setLayerSize(0, dp(24), dp(3))
            setLayerInset(0, 0, dp(6), 0, dp(6))
        }
    }
}
