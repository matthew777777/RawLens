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
 *  1. One-off messages (saved, errors, hints) for [MESSAGE_MS].
 *  2. Persistent capture state ("ZSL active", "ZSL warming").
 *
 * Feed it every status string with [post]. Running merges are not here: the gold
 * ring around the shutter shows them ([MergeRing]).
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
    private val rect = RectF()

    private var persistent: String? = null
    private var message: String? = null
    private var messageUntil = 0L

    private val expire = Runnable { message = null; refresh() }

    /** Any status string. */
    fun post(raw: String) {
        val text = raw.trim()
        if (text.isEmpty()) return
        val up = text.uppercase()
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

    private fun line(): String? {
        val live = message?.takeIf { System.currentTimeMillis() < messageUntil }
        return (live ?: persistent)?.let(Localization::text)
    }

    private fun refresh() {
        visibility = if (line() == null) GONE else VISIBLE
        requestLayout()
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val text = line()
        val padH = 14f * density
        main.textSize = 13f * scaled
        val maxW = MeasureSpec.getSize(widthMeasureSpec).takeIf { it > 0 } ?: Int.MAX_VALUE
        // A long (translated) message gets smaller letters instead of losing its ends.
        val natural = text?.let(main::measureText) ?: 0f
        val room = maxW - 2 * padH
        if (room > 0f && natural > room) main.textSize *= max(room / natural * 0.99f, 0.6f)
        val w = minOf(maxW, ((text?.let(main::measureText) ?: 0f) + 2 * padH).toInt())
        setMeasuredDimension(w, (main.fontSpacing + 12f * density).toInt())
    }

    override fun onDraw(canvas: Canvas) {
        val text = line() ?: return
        rect.set(0.5f * density, 0.5f * density, width - 0.5f * density, height - 0.5f * density)
        val r = 14f * density
        canvas.drawRoundRect(rect, r, r, bg)
        canvas.drawRoundRect(rect, r, r, stroke)
        canvas.drawText(text, (width - main.measureText(text)) / 2f, 6f * density - main.ascent(), main)
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(expire)
        super.onDetachedFromWindow()
    }

    companion object {
        private const val MESSAGE_MS = 2500L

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
            if (text.replace(MfsrSettings.LKR_SHORT_NAME, "").any { it.isLowerCase() }) return text   // the "v2" is no sentence case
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
