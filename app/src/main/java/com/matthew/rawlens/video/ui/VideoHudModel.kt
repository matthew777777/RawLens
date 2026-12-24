// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.roundToLong

/** Pure rules of the video HUD: shutter angle, timecode, media time, meter mapping, placement. */
internal object VideoHudModel {
    /** Angles offered above the shutter ruler; 172.8 is the flicker-free 1/50 at 24 fps. */
    val SHUTTER_ANGLES = listOf(45f, 90f, 172.8f, 180f, 360f)

    const val METER_FLOOR_DB = -48f
    const val METER_HOT_DB = -12f
    const val METER_CLIP_DB = -1f

    fun angleToNanos(angle: Float, fps: Int): Long =
        (angle.toDouble() / 360.0 * 1e9 / fps.coerceAtLeast(1)).roundToLong()

    fun nanosToAngle(nanos: Long, fps: Int): Float =
        (nanos.toDouble() * fps.coerceAtLeast(1) * 360.0 / 1e9).toFloat().coerceIn(0f, 360f)

    /** "180°", "172.8°", "3.6°": one decimal only where it says something. */
    fun angleLabel(angle: Float): String {
        val whole = angle.roundToInt()
        return if (abs(angle - whole) < 0.1f || angle >= 200f) "$whole°"
        else String.format(java.util.Locale.US, "%.1f°", angle)
    }

    /** Exposure times are quantised by the sensor: a chip counts as selected within 1 %. */
    fun sameAngle(a: Float, b: Float): Boolean = abs(a - b) <= b * 0.01f

    /** HH:MM:SS:FF at the record rate. */
    fun timecode(elapsedMs: Long, fps: Int): String {
        val rate = fps.coerceAtLeast(1)
        val frames = elapsedMs.coerceAtLeast(0) * rate / 1000
        val seconds = frames / rate
        return String.format(java.util.Locale.US, "%02d:%02d:%02d:%02d",
            seconds / 3600, seconds / 60 % 60, seconds % 60, frames % rate)
    }

    /** Record time that fits in [freeBytes] at [bitsPerSecond]; null when either is unknown. */
    fun minutesLeft(freeBytes: Long?, bitsPerSecond: Long): Long? =
        if (freeBytes == null || freeBytes <= 0 || bitsPerSecond <= 0) null
        else (freeBytes / (bitsPerSecond / 8.0) / 60.0).toLong()

    fun mediaLabel(minutes: Long?, freeBytes: Long?): String = when {
        minutes != null && minutes >= 100 -> "${minutes / 60}h%02d".format(java.util.Locale.US, minutes % 60)
        minutes != null -> "$minutes min"
        freeBytes != null && freeBytes > 0 -> "${freeBytes / 1_000_000_000} GB"
        else -> "—"
    }

    /** 0..1 along the meter for a dBFS level. */
    fun meterFraction(db: Float): Float = ((db - METER_FLOOR_DB) / -METER_FLOOR_DB).coerceIn(0f, 1f)

    /** Padding inside the turned HUD, in the user's frame. */
    data class Insets(val left: Int, val top: Int, val right: Int, val bottom: Int)

    /**
     * An open ruler covers [floating] px at the phone's bottom edge: the user's left at 90,
     * right at 270, top at 180. Upright it is far from the top bar, the only one shown.
     */
    fun insets(degrees: Int, floating: Int): Insets = when (degrees) {
        0 -> Insets(0, 0, 0, 0)
        90 -> Insets(floating, 0, 0, 0)
        180 -> Insets(0, floating, 0, 0)
        else -> Insets(0, 0, floating, 0)
    }

    /**
     * The scope ([scopeLength] long) sits at the phone's bottom edge. Returns the room the
     * bottom bar leaves free for it as (left, right).
     */
    fun scopeReserve(degrees: Int, scopeLength: Int): Pair<Int, Int> = when (degrees) {
        90 -> scopeLength to 0
        else -> 0 to scopeLength
    }
}
