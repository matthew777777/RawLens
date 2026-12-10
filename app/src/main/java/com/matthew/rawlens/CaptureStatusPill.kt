// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

/**
 * Centred status pill under the top bar (Leica-style one-line readout).
 *
 * Priority, highest first:
 *  1. Running merges ("HDR+ Merging", "LK-R Merging", "MFSR Merging") with three
 *     dots that light up in turn like a progress bar. Nothing else replaces them.
 *  2. One-off messages (saved, errors, hints) for [MESSAGE_MS], shown as a second
 *     line while a merge runs.
 *  3. Persistent capture state ("ZSL active", "ZSL warming").
 *
 * Feed it every status string with [post]; merge start/end is parsed from the
 * save-job strings ("<LABEL> MERGING" / "<LABEL> MERGED…" / "<LABEL> ERROR" /
 * "<LABEL> DNG SAVED"), so callers need no extra wiring.
 */
class CaptureStatusPill @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val density = resources.displayMetrics.density
    private val scaled = resources.displayMetrics.scaledDensity
    private val bg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xB3000000.toInt() }
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = density; color = 0x33FFFFFF
    }
    private val main = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFF7F8F4.toInt(); textSize = 13f * scaled
        typeface = Typeface.create("sans-serif-condensed-medium", Typeface.NORMAL)
        letterSpacing = 0.04f
    }
    private val sub = Paint(main).apply { color = 0xB3F7F8F4.toInt(); textSize = 11f * scaled }
    private val dot = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rect = RectF()

    /** Merge label -> jobs running (a second shot can queue behind the first). */
    private val merges = LinkedHashMap<String, Int>()
    private var persistent: String? = null
    private var message: String? = null
    private var messageUntil = 0L
    private var dotPhase = 0

    private val tick = object : Runnable {
        override fun run() {
            dotPhase = (dotPhase + 1) % 4
            invalidate()
            if (merges.isNotEmpty()) postDelayed(this, DOT_MS)
        }
    }
    private val expire = Runnable { message = null; refresh() }

    /** Any status string. Merge lifecycle strings drive the sticky merge line. */
    fun post(raw: String) {
        val text = raw.trim()
        if (text.isEmpty()) return
        val up = text.uppercase()
        val label = MERGE_LABELS.firstOrNull { up.startsWith("$it ") }
        when {
            label != null && (up == "$label MERGING" || up.startsWith("$label MERGING ")) -> {
                merges[label] = (merges[label] ?: 0) + 1
                refresh(); return
            }
            label != null && (up.startsWith("$label MERGED") || up.startsWith("$label ERROR") ||
                up.startsWith("$label DNG SAVED")) -> {
                val left = (merges[label] ?: 1) - 1
                if (left <= 0) merges.remove(label) else merges[label] = left
            }
        }
        if (isZslState(up)) {
            persistent = zslLabel(up)
            refresh(); return
        }
        message = prettify(text)
        messageUntil = System.currentTimeMillis() + MESSAGE_MS
        removeCallbacks(expire)
        postDelayed(expire, MESSAGE_MS)
        refresh()
    }

    /** Persistent ZSL line from the controller's ZSL state (null = none). */
    fun setPersistent(text: String?) {
        if (persistent == text) return
        persistent = text
        refresh()
    }

    fun clearMerges() { merges.clear(); refresh() }

    val mergeRunning: Boolean get() = merges.isNotEmpty()

    private fun lines(): Pair<String?, String?> {
        val live = message?.takeIf { System.currentTimeMillis() < messageUntil }
        if (merges.isNotEmpty()) {
            val names = merges.keys.joinToString(" + ")
            return "$names Merging" to live
        }
        return (live ?: persistent) to null
    }

    private fun refresh() {
        val (first, _) = lines()
        visibility = if (first == null) GONE else VISIBLE
        removeCallbacks(tick)
        if (merges.isNotEmpty()) postDelayed(tick, DOT_MS)
        requestLayout()
        invalidate()
    }

    private fun dotsWidth() = if (merges.isEmpty()) 0f else 3 * DOT_GAP * density + 2 * density

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val (first, second) = lines()
        val padH = 14f * density
        val w1 = (first?.let { main.measureText(it) } ?: 0f) + dotsWidth()
        val w2 = second?.let { sub.measureText(it) } ?: 0f
        val maxW = MeasureSpec.getSize(widthMeasureSpec).takeIf { it > 0 } ?: Int.MAX_VALUE
        val w = minOf(maxW, (max(w1, w2) + 2 * padH).toInt())
        val lineH = main.fontSpacing
        val h = (lineH + (if (second != null) sub.fontSpacing else 0f) + 12f * density).toInt()
        setMeasuredDimension(w, h)
    }

    override fun onDraw(canvas: Canvas) {
        val (first, second) = lines()
        first ?: return
        rect.set(0.5f * density, 0.5f * density, width - 0.5f * density, height - 0.5f * density)
        val r = 14f * density
        canvas.drawRoundRect(rect, r, r, bg)
        canvas.drawRoundRect(rect, r, r, stroke)
        val padTop = 6f * density
        val base1 = padTop - main.ascent()
        val w1 = main.measureText(first) + dotsWidth()
        val x1 = (width - w1) / 2f
        canvas.drawText(first, x1, base1, main)
        if (merges.isNotEmpty()) {
            // Three dots fill left to right, then reset: reads as a progress bar.
            val cy = base1 - main.textSize * 0.22f
            var cx = x1 + main.measureText(first) + DOT_GAP * density * 0.8f
            for (i in 0 until 3) {
                dot.color = if (i < dotPhase) ACCENT else 0x4DF7F8F4
                canvas.drawCircle(cx, cy, 1.8f * density, dot)
                cx += DOT_GAP * density
            }
        }
        if (second != null) {
            val base2 = base1 + main.descent() + (-sub.ascent())
            canvas.drawText(second, (width - sub.measureText(second)) / 2f, base2, sub)
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(tick); removeCallbacks(expire)
        super.onDetachedFromWindow()
    }

    companion object {
        private const val DOT_MS = 350L
        private const val MESSAGE_MS = 2500L
        private const val DOT_GAP = 7f
        private const val ACCENT = 0xFFDDC08D.toInt()
        private val MERGE_LABELS = listOf("HDR+", "LK-R", "MFSR")

        private fun isZslState(up: String) = up == "RAW ZSL OFF" || up == "ZSL WARMING" ||
            up == "ZSL WAITING" || up == "ZSL N/A • RAW" || up == "ZSL ACTIVE" || up == "ZSL READY"

        private fun zslLabel(up: String): String? = when (up) {
            "RAW ZSL OFF" -> null
            "ZSL WARMING", "ZSL WAITING" -> "ZSL warming"
            "ZSL N/A • RAW" -> "ZSL unavailable"
            else -> "ZSL active"
        }

        /** Sentence case for the pill: "SAVED DNG+JPG" -> "Saved DNG+JPG" (acronyms kept). */
        internal fun prettify(text: String): String {
            if (text.any { it.isLowerCase() }) return text
            return text.split(' ').joinToString(" ") { w ->
                val bare = w.trim('•', '×', ':')
                when {
                    bare.length <= 4 || bare.any { it.isDigit() || it == '+' || it == '-' || it == '/' } -> w
                    else -> w.first() + w.substring(1).lowercase()
                }
            }.replaceFirstChar { it.uppercaseChar() }
        }
    }
}
