// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.drawable.Drawable
import android.os.SystemClock
import android.view.View

/**
 * Gold ring over the shutter's white ring while a merge runs ([MergeProgress]). A foreground
 * drawable: no extra view, no layout change, and it follows the shutter in every layout.
 */
internal class MergeRing(
    private val progress: MergeProgress, private val density: Float, gold: Int,
    private val shown: () -> Boolean, private val upDegrees: () -> Float,
) : Drawable() {
    private val track = ring(0xB3101114.toInt())
    private val arc = ring(gold).apply { strokeCap = Paint.Cap.ROUND }
    private var ticking = false
    private val tick = Runnable { ticking = false; invalidateSelf() }

    private fun ring(color: Int) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 3.5f * density; this.color = color
    }
    private val trackAlpha = track.alpha

    override fun draw(canvas: Canvas) {
        val now = SystemClock.uptimeMillis()
        val alpha = progress.alpha(now)
        if (alpha <= 0f) return
        if (shown()) {
            val inset = track.strokeWidth / 2f
            val b = bounds
            val cx = b.exactCenterX()
            val cy = b.exactCenterY()
            val r = minOf(b.width(), b.height()) / 2f - inset
            track.alpha = (trackAlpha * alpha).toInt()
            arc.alpha = (255 * alpha).toInt()
            canvas.drawCircle(cx, cy, r, track)
            // Starts at the top as the user holds the phone.
            canvas.drawArc(cx - r, cy - r, cx + r, cy + r, upDegrees() - 90f,
                360f * progress.fraction(now).coerceAtLeast(0.01f), false, arc)
        }
        // Few redraws while running: the merge needs the GPU more than the ring does.
        if (!ticking) {
            ticking = true
            scheduleSelf(tick, now + if (progress.ending) 16L else 100L)
        }
    }

    /** Call after the progress got a message: redraws now, also when a slow tick is pending. */
    fun refresh() {
        unscheduleSelf(tick)
        ticking = false
        invalidateSelf()
    }

    override fun setAlpha(alpha: Int) = Unit
    override fun setColorFilter(filter: ColorFilter?) = Unit
    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

/** Merge times of this phone; no user setting, so outside the settings backup. */
private const val MERGE_TIMES = "merge_times"

internal fun MainActivity.newMergeProgress(): MergeProgress {
    val times = getSharedPreferences(MERGE_TIMES, Context.MODE_PRIVATE)
    return MergeProgress(
        expectedMs = { key -> times.getLong(key, 0L).takeIf { it > 0L } },
        learn = { key, ms -> times.edit().putLong(key, ms).apply() },
        tiles = LkrMerge::tileProgress)
}

internal fun MainActivity.attachMergeRing(progress: MergeProgress): MergeRing {
    val ring = MergeRing(progress, resources.displayMetrics.density, getColor(R.color.accent),
        shown = { !isVideoMode }, upDegrees = { controlRotationDegrees })
    (findViewById<View>(R.id.shutter).parent as View).foreground = ring
    return ring
}

/** What the merge time depends on, besides the engine. */
internal fun MainActivity.mergeSettingsKey(frames: Int, jpeg: Boolean): String =
    "${captureRawPixels / 1_000_000}|$frames|${mfsrSettings.superResolution2x}|${mfsrSettings.lkrZoom.name}|${hdrPlusSettings.highQuality}|$jpeg"
