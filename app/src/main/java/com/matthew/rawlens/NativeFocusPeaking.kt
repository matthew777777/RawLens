// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Bitmap
import java.nio.ByteBuffer

/** Native preview mask and RAW16/10/12 fast path. */
internal object NativeFocusPeaking {
    private val available = try { System.loadLibrary("rawLensFocusPeaking"); true }
        catch (_: LinkageError) { false } catch (_: SecurityException) { false }
    private val displayPixels = ThreadLocal<IntArray>()

    fun displayMask(preview: Bitmap): Bitmap? {
        if (!available) return null
        val width = preview.width
        val height = preview.height
        val count = width * height
        val pixels = displayPixels.get()?.takeIf { it.size >= count }
            ?: IntArray(count).also(displayPixels::set)
        preview.getPixels(pixels, 0, width, 0, 0, width, height)
        return try {
            displayMaskNative(pixels, width, height)
            Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
        } catch (_: LinkageError) {
            null
        }
    }

    private external fun displayMaskNative(pixels: IntArray, width: Int, height: Int)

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
