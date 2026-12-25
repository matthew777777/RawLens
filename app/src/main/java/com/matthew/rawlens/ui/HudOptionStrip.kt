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
import android.widget.LinearLayout
import android.widget.TextView

/** One choice in an option strip. */
internal class HudOption(val label: String, val selected: Boolean, val apply: () -> Unit)

internal fun hudRipple(context: Context): Drawable = RippleDrawable(
    ColorStateList.valueOf(context.getColor(R.color.accent_soft)), null,
    GradientDrawable().apply { cornerRadius = 12f * context.resources.displayMetrics.density; setColor(-1) })

/**
 * The row of choices a top bar cell opens, in video ([VideoHudView]) and in photo ([TopInfoView]).
 * A choice closes it, and so does time.
 */
internal class HudOptionStrip @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    LinearLayout(context, attrs) {
    var onClosed: () -> Unit = {}
    val isOpen: Boolean get() = visibility == VISIBLE

    private val density = resources.displayMetrics.density
    private val closeLater = Runnable { close() }
    private fun px(dp: Int) = (dp * density + 0.5f).toInt()

    init {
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
        removeAllViews()
        for (option in options) addView(chip(option), LayoutParams(0, px(44), 1f))
        alpha = 0f
        translationY = -4f * density
        visibility = VISIBLE
        animate().alpha(1f).translationY(0f).setDuration(140L).start()
        postDelayed(closeLater, TIMEOUT_MS)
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
        setAutoSizeTextTypeUniformWithConfiguration(8, 14, 1, TypedValue.COMPLEX_UNIT_DIP)
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setPadding(px(4), px(10), px(4), px(10))
        isSelected = option.selected
        setTextColor(context.getColor(if (option.selected) R.color.accent_dark else R.color.text_primary))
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

    private companion object {
        const val TIMEOUT_MS = 6_000L
    }
}
