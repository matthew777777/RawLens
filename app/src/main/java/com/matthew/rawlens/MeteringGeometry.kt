// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Camera2 crop in the coordinate system selected by distortion correction. */
internal object MeteringGeometry {
    fun activeArray(active: SensorActiveArray, preCorrection: SensorActiveArray?,
                    supportsDistortion: Boolean, correctionOff: Boolean): SensorActiveArray =
        if (supportsDistortion && correctionOff) preCorrection ?: active else active

    /**
     * Sensor crop to meter in: the intersection of the active array with the
     * result's reported crop. When the intersection collapses to a sliver the
     * two rectangles are not in the same coordinate space (a logical result's
     * crop against a physical sensor's array on composite routes): trust
     * whichever rectangle is usable on its own instead of metering a 1x1 box
     * the HAL ignores.
     */
    fun crop(active: SensorActiveArray, reported: SensorActiveArray?): SensorActiveArray {
        if (reported == null) return active
        val inter = SensorActiveArray(
            maxOf(active.left, reported.left), maxOf(active.top, reported.top),
            minOf(active.right, reported.right), minOf(active.bottom, reported.bottom))
        if (inter.width >= 2 && inter.height >= 2) return inter
        return if (reported.width >= 2 && reported.height >= 2) reported else active
    }

    /** Additional center crop used by a processed output with a different aspect ratio. */
    fun streamCrop(crop: SensorActiveArray, width: Int, height: Int): SensorActiveArray {
        if (width <= 0 || height <= 0 || crop.width <= 0 || crop.height <= 0) return crop
        return if (crop.width.toLong() * height > crop.height.toLong() * width) {
            val w = (crop.height.toLong() * width / height).toInt().coerceAtLeast(1)
            val left = crop.left + (crop.width - w) / 2
            SensorActiveArray(left, crop.top, left + w, crop.bottom)
        } else {
            val h = (crop.width.toLong() * height / width).toInt().coerceAtLeast(1)
            val top = crop.top + (crop.height - h) / 2
            SensorActiveArray(crop.left, top, crop.right, top + h)
        }
    }

    fun tap(x: Float, y: Float, crop: SensorActiveArray, rotation: Int, mirrored: Boolean): FaceRegion {
        val point = RawPreviewGeometry.sensorPoint(x.coerceIn(0f, 1f), y.coerceIn(0f, 1f), rotation, mirrored)
            .let { (u, v) -> VfLensWarp.toSource(u, v) }
        return box(point.first, point.second, crop)
    }

    /** Tap box (10 % of [crop] per side) around normalized ([u], [v]) in [crop], kept inside it. */
    fun box(u: Float, v: Float, crop: SensorActiveArray): FaceRegion {
        val cx = crop.left + (u.coerceIn(0f, 1f) * crop.width).toInt()
        val cy = crop.top + (v.coerceIn(0f, 1f) * crop.height).toInt()
        val hw = (crop.width * 0.05f).toInt().coerceIn(1, maxOf(1, crop.width / 2))
        val hh = (crop.height * 0.05f).toInt().coerceIn(1, maxOf(1, crop.height / 2))
        // Slide the box inside the crop instead of clipping it: an edge tap keeps the full
        // box (a quarter-size corner box is below what some HALs meter on).
        val left = (cx - hw).coerceIn(crop.left, maxOf(crop.left, crop.right - 2 * hw))
        val top = (cy - hh).coerceIn(crop.top, maxOf(crop.top, crop.bottom - 2 * hh))
        return FaceRegion(left, top, minOf(left + 2 * hw, crop.right), minOf(top + 2 * hh, crop.bottom))
    }
}
