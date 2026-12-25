// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.PopupWindow
import android.widget.ScrollView

/** The app's one "more actions" menu, opened from [anchor]; every entry closes it before it runs. */
internal class RawLensMenu(private val anchor: View) {
    private val context = anchor.context
    private fun dp(value: Int) = RawLensUi.dp(context, value)

    private val column = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(0, dp(8), 0, dp(8))
    }
    private val popup = PopupWindow(ScrollView(context).apply {
        isVerticalScrollBarEnabled = false
        addView(column)
    }, ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, true).apply {
        setBackgroundDrawable(context.getDrawable(R.drawable.menu_surface))
        elevation = dp(3).toFloat()
        isOutsideTouchable = true
    }

    fun action(label: String, destructive: Boolean = false, run: () -> Unit) {
        column.addView(Button(context).apply {
            text = label
            RawLensUi.styleButton(this)
            val ripple = android.util.TypedValue()
            context.theme.resolveAttribute(android.R.attr.selectableItemBackground, ripple, true)
            setBackgroundResource(ripple.resourceId)
            if (destructive) setTextColor(context.getColor(R.color.danger))
            gravity = Gravity.START or Gravity.CENTER_VERTICAL
            textSize = 14f
            minimumWidth = dp(200)
            minWidth = dp(200)
            setPadding(dp(16), 0, dp(24), 0)
            setOnClickListener { popup.dismiss(); run() }
        }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(48)))
    }

    fun show() = popup.showAsDropDown(anchor, 0, 0, Gravity.END)
}
