// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.util.Half
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Small JPEG thumbnails for captures Android cannot decode itself (JPEG XL),
 * written at save time from the pixels we already hold and read by the
 * gallery seat ([LastCaptureThumbnail]). Lives in the app cache: losing it only
 * costs the thumbnail.
 */
internal object CaptureThumbCache {
    private const val EDGE = 256

    private fun file(context: Context, uri: Uri) =
        File(File(context.cacheDir, "capture-thumbs"), "${uri.toString().hashCode().toUInt()}.jpg")

    /** Point-samples display-referred half-float RGBA ([width]x[height], row 0 = top). */
    fun saveFromHalfRgba(context: Context, uri: Uri, halfRgba: ByteBuffer, width: Int, height: Int, rotationDegrees: Int) {
        runCatching {
            val scale = maxOf(width, height).toFloat() / EDGE
            val tw = maxOf(1, (width / scale).toInt())
            val th = maxOf(1, (height / scale).toInt())
            val src = halfRgba.duplicate().order(ByteOrder.nativeOrder())
            val pixels = IntArray(tw * th)
            fun channel(index: Int): Int {
                val v = Half.toFloat(src.getShort(index * 2))
                return (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            }
            for (y in 0 until th) {
                val sy = minOf(height - 1, (y * scale).toInt())
                for (x in 0 until tw) {
                    val sx = minOf(width - 1, (x * scale).toInt())
                    val base = (sy * width + sx) * 4
                    pixels[y * tw + x] = (0xFF shl 24) or (channel(base) shl 16) or
                        (channel(base + 1) shl 8) or channel(base + 2)
                }
            }
            var bitmap = Bitmap.createBitmap(pixels, tw, th, Bitmap.Config.ARGB_8888)
            if (rotationDegrees % 360 != 0) {
                bitmap = Bitmap.createBitmap(bitmap, 0, 0, tw, th,
                    Matrix().apply { postRotate(rotationDegrees.toFloat()) }, true)
            }
            val target = file(context, uri)
            target.parentFile?.mkdirs()
            target.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        }
    }

    fun load(context: Context, uri: Uri): Bitmap? =
        file(context, uri).takeIf { it.isFile }?.let { runCatching { BitmapFactory.decodeFile(it.path) }.getOrNull() }
}
