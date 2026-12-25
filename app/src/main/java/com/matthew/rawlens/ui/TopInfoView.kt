// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import android.view.ViewGroup
import kotlin.math.abs
import kotlin.math.roundToInt

/** What the photo cells in the top bar say. [feature] is null while no merge or other special mode is on. */
internal data class TopInfoCells(val format: String, val feature: String?) {
    companion object {
        /**
         * From the hidden top-bar labels. The sensor mode (DCG14, 2×, 120 FPS) and the size are left
         * out: the lens button already names them.
         */
        fun of(badge: String, tags: String): TopInfoCells {
            val format = badge.split(" · ", " • ").firstOrNull { part ->
                listOf("JPEG", "JXL", "DNG").any(part::contains)
            }?.trim()?.replace(" + ", "+") ?: "RAW"
            // The timer has its own tool beside these cells.
            val active = tags.split(" · ").map(String::trim)
                .filter { it.isNotEmpty() && !it.matches(Regex("""\d+S""")) }
            return TopInfoCells(format, active.firstOrNull()?.let { if (active.size > 1) "$it +${active.size - 1}" else it })
        }

        /**
         * Cell widths for captions [captions] px wide: at least [least], more for a long caption,
         * all scaled down together when they pass [room].
         */
        fun widths(captions: List<Float>, least: Float, gap: Float, room: Float): List<Float> {
            val natural = captions.map { maxOf(it + gap, least) }
            val scale = (room / natural.sum()).coerceAtMost(1f)
            return natural.map { it * scale }
        }
    }
}

/** The photo cells, in reading order; each opens its own option strip. */
internal enum class TopInfoSlot(val icon: Int) {
    FORMAT(R.drawable.ic_info_photo), MERGE(R.drawable.ic_info_merge)
}

/**
 * Two buttons in the top bar between the settings button and the camera hole: the file format, and
 * the merge (gold while one is on). Drawn like the tools beside them ([HudToolView]); each turns
 * in place with the phone.
 */
internal class TopInfoView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    ViewGroup(context, attrs), RotatingContent {
    var onSlot: (TopInfoSlot) -> Unit = {}
    /** Held cell; true when the hold did something. */
    var onSlotHeld: (TopInfoSlot) -> Boolean = { false }

    override var contentRotation = 0f
        set(value) {
            if (field == value) return
            field = value
            cells.values.forEach { it.contentRotation = value }
            requestLayout()
        }
    private val density = resources.displayMetrics.density
    private val cells = TopInfoSlot.entries.associateWith { slot ->
        Cell(context, slot).also { cell ->
            cell.setOnClickListener { onSlot(slot) }
            cell.setOnLongClickListener { onSlotHeld(slot) }
            addView(cell)
        }
    }

    init { clipChildren = false }

    fun show(info: TopInfoCells) {
        val format = cells.getValue(TopInfoSlot.FORMAT)
        val merge = cells.getValue(TopInfoSlot.MERGE)
        val changed = format.set(info.format, false) or merge.set(info.feature ?: "MERGE", info.feature != null)
        format.contentDescription = "Capture format ${info.format}. Tap to choose, hold to switch JPEG and JXL."
        merge.contentDescription = "Merge ${info.feature ?: "off"}. Tap to choose."
        if (changed) requestLayout()
    }

    /** Marks the cell whose strip is open; null = none. */
    fun markOpen(slot: TopInfoSlot?) = cells.forEach { (key, cell) -> cell.isSelected = key == slot }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) =
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), MeasureSpec.getSize(heightMeasureSpec))

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        // On its side a caption runs along the bar's height, so every cell needs the same width.
        val sideways = abs(contentRotation.roundToInt()) % 180 == 90
        val captions = cells.values.map { if (sideways) 0f else it.captionWidth() }
        val widths = TopInfoCells.widths(captions, (if (sideways) 54f else 46f) * density, GAP_DP * density, (r - l).toFloat())
        var left = 0f
        cells.values.forEachIndexed { i, cell ->
            val from = left.roundToInt()
            left += widths[i]
            val to = left.roundToInt()
            cell.measure(MeasureSpec.makeMeasureSpec(to - from, MeasureSpec.EXACTLY),
                MeasureSpec.makeMeasureSpec(b - t, MeasureSpec.EXACTLY))
            cell.layout(from, 0, to, b - t)
        }
    }

    private class Cell(context: Context, slot: TopInfoSlot) : View(context), RotatingContent {
        override var contentRotation = 0f
            set(value) { if (field != value) { field = value; invalidate() } }
        private val density = resources.displayMetrics.density
        private val icon = context.getDrawable(slot.icon)!!.mutate()
        private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            textAlign = Paint.Align.CENTER
            letterSpacing = 0.06f
            textSize = 9f * density
        }
        private val mark = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.accent) }
        /** Merge without a merge: the name of the control, in the grey of a tool that is off. */
        private val quiet = slot == TopInfoSlot.MERGE
        private var caption = ""
        private var gold = false

        init {
            isClickable = true
            isFocusable = true
            background = hudRipple(context)
        }

        /** True when the caption, and with it the width, changed. */
        fun set(caption: String, gold: Boolean): Boolean {
            if (this.caption == caption && this.gold == gold) return false
            this.caption = caption
            this.gold = gold
            invalidate()
            return true
        }

        fun captionWidth(): Float = text.measureText(Localization.text(caption))

        override fun onDraw(canvas: Canvas) {
            val sideways = abs(contentRotation.roundToInt()) % 180 == 90
            val cx = width / 2f
            val cy = height / 2f
            val half = 11f * density
            val color = context.getColor(if (gold) R.color.accent else R.color.text_primary)
            canvas.save()
            canvas.rotate(contentRotation, cx, cy)
            icon.setTint(color)
            icon.setBounds((cx - half).toInt(), (cy - 6f * density - half).toInt(),
                (cx + half).toInt(), (cy - 6f * density + half).toInt())
            icon.draw(canvas)
            text.color = if (quiet && !gold) context.getColor(R.color.text_secondary) else color
            val shown = Localization.text(caption)
            // Side by side, a caption must sit clearly nearer to its own icon than to the next one.
            val room = if (sideways) height.toFloat() else width - GAP_DP * density * 0.7f
            text.textScaleX = (room / text.measureText(shown)).coerceIn(0.6f, 1f)
            canvas.drawText(shown, cx, cy + (if (sideways) 15f else 17f) * density, text)
            text.textScaleX = 1f
            canvas.restore()
            // The open cell is marked as in video.
            if (isSelected) canvas.drawRoundRect(cx - 9f * density, height - 2f * density, cx + 9f * density,
                height.toFloat(), density, density, mark)
        }
    }

    private companion object {
        const val GAP_DP = 14f
    }
}
