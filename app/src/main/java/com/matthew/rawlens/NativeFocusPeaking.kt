// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Bitmap
import java.nio.ByteBuffer

/** Native preview mask and RAW16/10/12 fast path. */
internal object NativeFocusPeaking {
    private val available = try { System.loadLibrary("rawLensFocusPeaking"); true }
        catch (_: LinkageError) { false } catch (_: SecurityException) { false }
    /**
     * Peaking mask of an ARGB_8888 [preview] as an ALPHA_8 bitmap of the same
     * size. [reuse] (matching size, ALPHA_8, mutable, not on screen) is
     * overwritten instead of allocating: the overlay double-buffers, so the
     * live refresh allocates nothing per frame.
     */
    fun displayMask(preview: Bitmap, reuse: Bitmap? = null): Bitmap? {
        if (!available || preview.config != Bitmap.Config.ARGB_8888) return null
        val target = reuse?.takeIf {
            it.isMutable && !it.isRecycled && it.config == Bitmap.Config.ALPHA_8 &&
                it.width == preview.width && it.height == preview.height
        } ?: Bitmap.createBitmap(preview.width, preview.height, Bitmap.Config.ALPHA_8)
        return try {
            if (displayMaskBitmapNative(preview, target)) target else null
        } catch (_: LinkageError) {
            null
        }
    }

    private external fun displayMaskBitmapNative(source: Bitmap, target: Bitmap): Boolean

    fun sample(raw: ByteBuffer, width: Int, height: Int, rowStride: Int, pixelStride: Int,
               packedBits: Int, cfa: Int, black: FloatArray, white: Float,
               profile: DoubleArray?, cols: Int, rows: Int): IntArray? {
        if (!available || !raw.isDirect) return null
        val points = IntArray(cols * rows * 2)
        val calibration = floatArrayOf(white, black[0], black[1], black[2], black[3])
        return try {
            if (sampleNative(raw, width, height, rowStride, pixelStride, packedBits, cfa,
                calibration, profile ?: DoubleArray(8), cols, rows, points)) points else null
        } catch (_: LinkageError) { null } catch (_: IllegalArgumentException) { null }
    }

    private external fun sampleNative(raw: ByteBuffer, width: Int, height: Int, rowStride: Int,
        pixelStride: Int, packedBits: Int, cfa: Int, calibration: FloatArray, profile: DoubleArray,
        cols: Int, rows: Int, points: IntArray): Boolean
}
