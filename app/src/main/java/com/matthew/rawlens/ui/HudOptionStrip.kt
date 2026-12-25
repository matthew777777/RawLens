// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView

/** One choice in an option strip, with a small picture above its name when [icon] is given. */
internal class HudOption(val label: String, val selected: Boolean, val icon: (() -> Drawable)? = null,
    val description: String? = null, val apply: () -> Unit)

internal fun hudRipple(context: Context): Drawable = RippleDrawable(
    ColorStateList.valueOf(context.getColor(R.color.accent_soft)), null,
    GradientDrawable().apply { cornerRadius = 12f * context.resources.displayMetrics.density; setColor(-1) })

/**
 * The row of choices a top bar cell opens, in video ([VideoHudView]) and in photo ([TopInfoView]).
 * A choice closes it, and so does time. Many choices take several rows.
 */
internal class HudOptionStrip @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    LinearLayout(context, attrs) {
    var onClosed: () -> Unit = {}
    val isOpen: Boolean get() = visibility == VISIBLE

    private val density = resources.displayMetrics.density
    private var options = emptyList<HudOption>()
    private var perRow = 0
    private val closeLater = Runnable { close() }
    private fun px(dp: Int) = (dp * density + 0.5f).toInt()

    init {
        orientation = VERTICAL
        visibility = GONE
        isClickable = true // A miss between two choices must not focus the picture.
        setPadding(px(4), px(4), px(4), px(4))
        background = GradientDrawable().apply {
            cornerRadius = 14f * density
            setColor(0xF2121417.toInt())
            setStroke(px(1), context.getColor(R.color.outline))
        }
    }

    fun open(options: List<HudOption>) {
        removeCallbacks(closeLater)
        this.options = options
        val margins = layoutParams as? MarginLayoutParams
        fill(((parent as? View)?.width ?: 0) - (margins?.leftMargin ?: 0) - (margins?.rightMargin ?: 0))
        alpha = 0f
        translationY = -4f * density
        visibility = VISIBLE
        animate().alpha(1f).translationY(0f).setDuration(140L).start()
        postDelayed(closeLater, TIMEOUT_MS)
    }

    private fun fill(width: Int) {
        perRow = perRow(options.size, (width - paddingLeft - paddingRight) / density)
        removeAllViews()
        for (choices in options.chunked(perRow)) addView(LinearLayout(context).apply {
            for (option in choices) addView(chip(option),
                LayoutParams(0, px(if (option.icon != null) 56 else 44), 1f))
            // A short last row keeps the columns of the rows above.
            if (choices.size < perRow) addView(View(context), LayoutParams(0, 1, (perRow - choices.size).toFloat()))
        }, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
    }

    /** The phone turned under an open strip: the edge it lies on has another length. */
    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w != oldw && isOpen && perRow(options.size, (w - paddingLeft - paddingRight) / density) != perRow)
            post { if (isOpen) fill(width) }
    }

    fun close() {
        removeCallbacks(closeLater)
        if (!isOpen) return
        animate().cancel()
        visibility = GONE
        onClosed()
    }

    private fun chip(option: HudOption) = TextView(context).apply {
        text = option.label
        gravity = Gravity.CENTER
        maxLines = 1
        setAutoSizeTextTypeUniformWithConfiguration(8, if (option.icon != null) 11 else 14, 1, TypedValue.COMPLEX_UNIT_DIP)
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        val side = px(if (option.icon != null) 6 else 10)
        setPadding(px(4), side, px(4), side)
        option.description?.let { contentDescription = it }
        isSelected = option.selected
        val color = context.getColor(if (option.selected) R.color.accent_dark else R.color.text_primary)
        setTextColor(color)
        option.icon?.invoke()?.let {
            it.setTint(color)
            setCompoundDrawablesWithIntrinsicBounds(null, it, null, null)
        }
        background = if (option.selected) GradientDrawable().apply {
            cornerRadius = 10f * density
            setColor(context.getColor(R.color.accent))
        } else hudRipple(context)
        setOnClickListener {
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            close()
            if (!option.selected) option.apply()
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(closeLater)
        super.onDetachedFromWindow()
    }

    companion object {
        private const val TIMEOUT_MS = 6_000L
        private const val ONE_ROW = 7
        private const val LEAST_DP = 72f

        /** Choices per row for [count] of them on [widthDp]; up to seven always share one row. */
        fun perRow(count: Int, widthDp: Float): Int {
            if (count <= ONE_ROW) return count.coerceAtLeast(1)
            val fit = (widthDp / LEAST_DP).toInt().coerceIn(ONE_ROW / 2, count)
            val rows = (count + fit - 1) / fit
            return (count + rows - 1) / rows
        }
    }
}
