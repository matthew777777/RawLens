// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/** Canonical OrientationEventListener/sensor rotation -> EXIF orientation mapping. */
object CaptureOrientation {
    fun exif(
        sensorOrientationDegrees: Int,
        deviceOrientationDegrees: Int,
        frontFacing: Boolean
    ): Int {
        val sensor = normalizeQuarterTurn(sensorOrientationDegrees)
        val listener = normalizeQuarterTurn(deviceOrientationDegrees)

        // OrientationEventListener angles run in the opposite rotational sense from the
        // display/device rotation convention used by Camera2's JPEG orientation formula.
        // Convert the listener angle first, then apply the documented Camera2 convention.
        //
        // Example for the common 90-degree back-camera sensor mount:
        //   portrait listener=0   -> EXIF 6 (rotate 90 CW)
        //   phone CCW 90 listener=270 -> EXIF 1 (native landscape, no rotation)
        //   phone CW  90 listener=90  -> EXIF 3 (rotate 180)
        val deviceRotation = (360 - listener) % 360
        val sign = if (frontFacing) 1 else -1
        return when ((sensor + sign * deviceRotation + 360) % 360) {
            90 -> 6
            180 -> 3
            270 -> 8
            else -> 1
        }
    }

    /** Clockwise display rotation (0/90/180/270) for the same EXIF code, e.g. an MP4 orientation hint. */
    fun degrees(sensorOrientationDegrees: Int, deviceOrientationDegrees: Int, frontFacing: Boolean): Int =
        degreesFromExif(exif(sensorOrientationDegrees, deviceOrientationDegrees, frontFacing))

    internal fun degreesFromExif(orientation: Int): Int = when (orientation) {
        6 -> 90
        3 -> 180
        8 -> 270
        else -> 0
    }

    private fun normalizeQuarterTurn(value: Int): Int =
        ((((value % 360) + 360) % 360 + 45) / 90 * 90) % 360
}

/** Clockwise adjustment relative to the file's declared display orientation. */
internal enum class ExportRotation(val label: String, private val turns: Int) {
    FROM_DNG("From source", 0),
    RIGHT("Rotate 90° clockwise", 1),
    HALF_TURN("Rotate 180°", 2),
    LEFT("Rotate 90° counterclockwise", 3);

    fun applyTo(exif: Int): Int {
        val upright = listOf(1, 6, 3, 8)
        val mirrored = listOf(2, 7, 4, 5)
        val cycle = if (exif in mirrored) mirrored else upright
        return cycle[(cycle.indexOf(exif).coerceAtLeast(0) + turns) % cycle.size]
    }
}
