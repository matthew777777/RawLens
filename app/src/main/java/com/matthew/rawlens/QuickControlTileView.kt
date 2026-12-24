// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.text.Layout
import android.text.SpannableString
import android.text.Spanned
import android.text.StaticLayout
import android.text.TextPaint
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.util.AttributeSet
import android.widget.TextView
import kotlin.math.ceil
import kotlin.math.roundToInt

/** Fixed touch target and background; text is laid out inside its rotated available bounds. */
class QuickControlTileView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : TextView(context, attrs), RotatingContent {
    override var contentRotation = 0f
        set(value) { if (field != value) { field = value; invalidate() } }

    var showsChoice = false
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    private val indicator = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
    }
    private val activeColor = context.getColor(R.color.accent)
    private val titleColor = context.getColor(R.color.text_secondary)
    private val choiceColor = context.getColor(R.color.text_secondary)

    private data class Key(val text: String, val width: Int, val height: Int, val quarterTurn: Boolean, val color: Int, val size: Float, val typeface: Typeface?)
    private var lastKey: Key? = null
    private var textLayout: StaticLayout? = null

    init {
        // Digits of equal width: counts and seconds do not jitter.
        fontFeatureSettings = "tnum"
    }

    override fun drawableStateChanged() {
        super.drawableStateChanged()
        val scale = if (isPressed) 0.96f else 1f
        if (scaleX != scale) animate().scaleX(scale).scaleY(scale).setDuration(if (isPressed) 80L else 120L).start()
    }

    override fun onDraw(canvas: Canvas) {
        val quarterTurn = ((contentRotation.roundToInt() % 180) + 180) % 180 == 90
        val density = resources.displayMetrics.density
        val inset = 2f * density
        val sideInset = if (showsChoice && isEnabled) inset + 4f * density else inset
        val availableWidth = ((if (quarterTurn) height else width) - sideInset * 2).toInt().coerceAtLeast(1)
        val availableHeight = ((if (quarterTurn) width else height) - inset * 2).coerceAtLeast(1f)
        val key = Key(text.toString(), availableWidth, availableHeight.toInt(), quarterTurn, if (isSelected) activeColor else currentTextColor, textSize, typeface)
        if (lastKey != key) {
            val lines = key.text.lines().toMutableList()
            if (lines.size == 2) {
                val state = lines[1].substringBefore(" · ")
                val detail = lines[1].substringAfter(" · ", "")
                lines[1] = when (state) {
                    "UNAVAILABLE" -> "N/A"
                    "WARMING" -> "WAIT"
                    "RAW HDR TEST" -> "HDR TEST"
                    else -> state
                }
                if (detail.isNotEmpty()) {
                    lines[1] += " · $detail"
                }
            }
            // Small quiet name over the value, worded as in the look panel. The TextView keeps its
            // original text for accessibility and automation.
            val label = SpannableString(lines.joinToString("\n") { Localization.text(QuickTileLabel.pretty(it)) })
            val split = label.indexOf('\n')
            if (split >= 0) {
                label.setSpan(RelativeSizeSpan(.76f), 0, split, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                label.setSpan(ForegroundColorSpan(titleColor), 0, split, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
            val textPaint = TextPaint(paint).apply { color = key.color }
            var longest = 1f
            var start = 0
            for (i in 0..label.length) if (i == label.length || label[i] == '\n') {
                longest = maxOf(longest, Layout.getDesiredWidth(label, start, i, textPaint))
                start = i + 1
            }
            fun layout(width: Int) = StaticLayout.Builder.obtain(label, 0, label.length, textPaint, width)
                .setAlignment(Layout.Alignment.ALIGN_CENTER).setIncludePad(false)
                .setLineSpacing(resources.displayMetrics.density * 2, 1f).build()
            val natural = layout(ceil(longest).toInt().coerceAtLeast(1))
            textPaint.textSize *= QuickTileTextFit.scale(longest, natural.height.toFloat(), (availableWidth - 1).coerceAtLeast(1).toFloat(), availableHeight)
            textLayout = layout(availableWidth)
            lastKey = key
        }
        val layout = textLayout ?: return
        val checkpoint = canvas.save()
        canvas.translate(width / 2f, height / 2f)
        canvas.rotate(contentRotation)
        if (showsChoice && isEnabled) {
            indicator.color = choiceColor
            indicator.strokeWidth = density
            val textWidth = (0 until layout.lineCount).maxOf { layout.getLineWidth(it) }
            val x = minOf(availableWidth / 2f + 2f * density, textWidth / 2f + 5f * density)
            val half = 2f * density
            canvas.drawLine(x - half, -half, x + half, 0f, indicator)
            canvas.drawLine(x + half, 0f, x - half, half, indicator)
        }
        canvas.translate(-availableWidth / 2f, -layout.height / 2f)
        layout.draw(canvas)
        canvas.restoreToCount(checkpoint)
    }
}
