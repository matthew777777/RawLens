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
import android.text.style.StyleSpan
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
    var valueFirst = false
        set(value) {
            if (field == value) return
            field = value
            lastKey = null
            invalidate()
        }
    private val indicator = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
    }
    private val activeColor = context.getColor(R.color.accent)
    private val choiceColor = context.getColor(R.color.text_secondary)

    private data class Key(val text: String, val width: Int, val height: Int, val quarterTurn: Boolean, val color: Int, val size: Float, val typeface: Typeface?)
    private var lastKey: Key? = null
    private var textLayout: StaticLayout? = null

    override fun onDraw(canvas: Canvas) {
        val quarterTurn = ((contentRotation.roundToInt() % 180) + 180) % 180 == 90
        val density = resources.displayMetrics.density
        val inset = 2f * density
        val sideInset = if (showsChoice && isEnabled) 6f * density else inset
        val availableWidth = ((if (quarterTurn) height else width) - sideInset * 2).toInt().coerceAtLeast(1)
        val availableHeight = ((if (quarterTurn) width else height) - inset * 2).coerceAtLeast(1f)
        val key = Key(text.toString(), availableWidth, availableHeight.toInt(), quarterTurn, currentTextColor, textSize, typeface)
        if (lastKey != key) {
            val lines = key.text.lines().toMutableList()
            if (lines.isNotEmpty()) lines[0] = when (lines[0].uppercase()) {
                "D-LIGHTING" -> "D-LIGHT"
                "AE METER" -> "METER"
                "FRAME RATE" -> "FPS"
                else -> lines[0]
            }
            if (lines.size == 2) {
                val state = lines[1].substringBefore(" · ")
                val detail = lines[1].substringAfter(" · ", "")
                lines[1] = when (state) {
                    "UNAVAILABLE" -> "N/A"
                    "WARMING" -> "WAIT"
                    "RAW HDR TEST" -> "HDR TEST"
                    else -> state
                }
                if (quarterTurn && lines[0] == "LK-R") {
                    if (lines[1].startsWith("AUTO HDR ")) {
                        lines[1] = lines[1].removePrefix("AUTO ")
                        lines.add(1, "AUTO")
                    }
                    if (detail.isNotEmpty()) lines.add(detail)
                } else if (detail.isNotEmpty()) {
                    lines[1] += " · $detail"
                }
            }
            // Keep the original TextView text for accessibility and automation.
            val swapTitleAndValue = lines.size == 2 && valueFirst
            if (swapTitleAndValue) {
                val name = lines[0]
                lines[0] = lines[1]
                lines[1] = name
            }
            val label = SpannableString(lines.joinToString("\n"))
            val split = label.indexOf('\n')
            if (split >= 0) {
                val titleStart = if (swapTitleAndValue) split + 1 else 0
                val titleEnd = if (swapTitleAndValue) label.length else split
                label.setSpan(RelativeSizeSpan(if (valueFirst) .72f else .9f),
                    titleStart, titleEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                val muted = (currentTextColor and 0x00ffffff) or (((currentTextColor ushr 24) * .78f).toInt() shl 24)
                label.setSpan(ForegroundColorSpan(muted), titleStart, titleEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                val valueStart = if (swapTitleAndValue) 0 else split + 1
                val valueEnd = if (swapTitleAndValue) split else label.length
                label.setSpan(StyleSpan(Typeface.BOLD), valueStart, valueEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
            val textPaint = TextPaint(paint).apply { color = currentTextColor }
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
        if (isSelected && text.indexOf('\n') >= 0 && currentTextColor != context.getColor(R.color.accent_dark)) {
            indicator.color = activeColor
            val y = maxOf(-availableHeight / 2f + 2f * density, -layout.height / 2f - 3f * density)
            canvas.drawCircle(0f, y, 1.5f * density, indicator)
        }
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
