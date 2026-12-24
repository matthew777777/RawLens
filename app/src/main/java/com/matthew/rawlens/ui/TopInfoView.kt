// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

/** What the photo info in the top bar says. Null parts have no cell. */
internal data class TopInfoCells(val format: String, val size: String?, val feature: String?) {
    /**
     * Two cells at most, three stand too close (user 2026-12-22): a special mode takes the
     * size's place. With LK-R and MFSR the round button by the shutter shows the output size.
     */
    val second: String? get() = feature ?: size

    companion object {
        private val DIMENSIONS = Regex("""(\d+)\s*[×x]\s*(\d+)""")
        private val MEGAPIXELS = Regex("""(\d+(?:\.\d+)?) MP""")

        /**
         * From the hidden top-bar labels. The sensor mode (DCG14, 2×, 120 FPS) and its bit depth
         * are left out: the lens button already names the mode.
         */
        fun of(badge: String, sensor: String, tags: String): TopInfoCells {
            val format = badge.split(" · ", " • ").firstOrNull { part ->
                listOf("JPEG", "JXL", "DNG").any(part::contains)
            }?.trim()?.replace(" + ", "+") ?: "RAW"
            // A badge that names a size means the finished photo: "200 → 50 MP".
            val named = MEGAPIXELS.findAll(badge).lastOrNull()?.groupValues?.get(1)?.toDouble()
            val measured = DIMENSIONS.find(sensor)?.let {
                it.groupValues[1].toDouble() * it.groupValues[2].toDouble() / 1e6
            }
            // The timer has its own tool beside these cells.
            val active = tags.split(" · ").map(String::trim)
                .filter { it.isNotEmpty() && !it.matches(Regex("""\d+S""")) }
            return TopInfoCells(format, (named ?: measured)?.let(::megapixels),
                active.firstOrNull()?.let { if (active.size > 1) "$it +${active.size - 1}" else it })
        }

        private fun megapixels(value: Double): String =
            if (value >= 9.95) "${value.roundToInt()} MP"
            else String.format(Locale.ROOT, "%.1f", value).removeSuffix(".0") + " MP"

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

/**
 * Photo info in the top bar between the settings button and the camera hole: the format, then
 * the size or, in gold, the merge or other special mode that is on. Drawn like the tools beside it
 * ([HudToolView]); each cell turns in place with the phone. Not clickable: taps reach the
 * format switch under it.
 */
class TopInfoView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    View(context, attrs), RotatingContent {
    override var contentRotation = 0f
        set(value) { if (field != value) { field = value; invalidate() } }
    private val density = resources.displayMetrics.density
    private val photoIcon = context.getDrawable(R.drawable.ic_info_photo)!!.mutate()
    private val sizeIcon = context.getDrawable(R.drawable.ic_info_size)!!.mutate()
    private val featureIcon = context.getDrawable(R.drawable.ic_info_merge)!!.mutate()
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        textAlign = Paint.Align.CENTER
        letterSpacing = 0.06f
        textSize = 9f * density
    }
    private var cells: TopInfoCells? = null

    internal fun show(cells: TopInfoCells, description: String) {
        contentDescription = description
        if (this.cells == cells) return
        this.cells = cells
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val cells = cells ?: return
        val shown = listOfNotNull(photoIcon to cells.format, cells.second?.let {
            (if (cells.feature != null) featureIcon else sizeIcon) to it
        })
        val gap = 14f * density
        // On its side a caption runs along the bar's height, so every cell needs the same width.
        val sideways = abs(contentRotation.roundToInt()) % 180 == 90
        val captions = shown.map { if (sideways) 0f else text.measureText(it.second) }
        val widths = TopInfoCells.widths(captions, (if (sideways) 54f else 46f) * density, gap, width.toFloat())
        // Side by side, a caption must sit clearly nearer to its own icon than to the next one.
        val captionY = (if (sideways) 15f else 17f) * density
        val half = 11f * density
        val cy = height / 2f
        var left = 0f
        shown.forEachIndexed { i, (icon, caption) ->
            val cx = left + widths[i] / 2f
            left += widths[i]
            val color = context.getColor(if (icon === featureIcon) R.color.accent else R.color.text_primary)
            canvas.save()
            canvas.rotate(contentRotation, cx, cy)
            icon.setTint(color)
            icon.setBounds((cx - half).toInt(), (cy - 6f * density - half).toInt(),
                (cx + half).toInt(), (cy - 6f * density + half).toInt())
            icon.draw(canvas)
            text.color = color
            val room = if (sideways) height.toFloat() else widths[i] - gap * 0.7f
            text.textScaleX = (room / text.measureText(caption)).coerceIn(0.6f, 1f)
            canvas.drawText(caption, cx, cy + captionY, text)
            text.textScaleX = 1f
            canvas.restore()
        }
    }
}
