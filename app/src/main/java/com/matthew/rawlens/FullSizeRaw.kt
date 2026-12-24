// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.graphics.Rect
import android.media.Image
import android.os.Build
import java.io.IOException
import java.nio.ByteBuffer
import java.time.Duration

/** Full-size stills whose reader has no CPU usage, so Image planes cannot be read. */
internal object FullSizeRaw {
    private val library by lazy { System.loadLibrary("rawLensFullSizeRaw") }

    /**
     * Native copy of [image]'s top-left part, at most [scale] x the binned pixel array: vivo
     * buffers can be wider than the sensor (8192 vs 8160). Free [RawImageView.buffer] with [free].
     * [sensorBlock] 2/4 (with [black] >= 0): the copy is block-CFA data, so its per-position sub-pixel
     * gain pattern is measured and divided out first (block_gain_flatten.h), also for a quad kept as is.
     */
    @Throws(IOException::class)
    fun copy(image: Image, pixelWidth: Int, pixelHeight: Int, block: Int, order: Int,
             sensorBlock: Int = 1, black: Float = -1f, white: Float = 0f,
             /** Also the network's RGB, for one-step development; missing when the network did not run. */
             wantRgb: Boolean = false,
             /** How much noise the learned remosaic removes ([HgfNoise]); 1 for frames that will be merged. */
             noiseScale: Float = 1f): RawImageView {
        if (Build.VERSION.SDK_INT >= 33) image.fence.use { fence ->
            if (fence.isValid && !fence.await(Duration.ofSeconds(3))) throw IOException("RAW buffer fence timed out")
        }
        library
        val rgb = if (wantRgb) arrayOfNulls<ByteBuffer>(1) else null
        val (width, height) = cropSize(image.width, image.height, pixelWidth, pixelHeight)
        if (image.format == ImageFormat.RAW10) {
            val plane = image.planes[0]
            val bytes = nativeCopyRaw10(plane.buffer, plane.rowStride, width and 3.inv(), height, block, order,
                sensorBlock, black, white, rgb, noiseScale)
                ?: throw IOException("RAW10 copy failed")
            val w = width and 3.inv()
            return RawImageView(w, height, ImageFormat.RAW_SENSOR, image.timestamp, Rect(0, 0, w, height), bytes, w * 2, 2, 1,
                networkRgb = rgb?.get(0))
        }
        // Quad (block 2) stays quad: the Quad-Bayer demosaic and a 4x4-CFA DNG take it as is.
        val bytes = (image.hardwareBuffer ?: throw IOException("RAW image has no hardware buffer")).use {
            nativeCopy(it, width, height, if (block == 2) 1 else block, order, sensorBlock, black, white, rgb, noiseScale)
        } ?: throw IOException("RAW copy failed")
        val divisor = if (block == 4) 2 else 1
        val w = width / divisor
        val h = height / divisor
        return RawImageView(w, h, image.format, image.timestamp, Rect(0, 0, w, h), bytes, w * 2, 2, 1,
            quadBayer = block == 2, networkRgb = rgb?.get(0))
    }

    /** Native buffer of [bytes]; free with [free]. */
    @Throws(IOException::class)
    fun allocate(bytes: Long): ByteBuffer {
        library
        return nativeAllocate(bytes) ?: throw IOException("RAW buffer allocation failed")
    }

    fun free(view: RawImageView) {
        view.buffer?.let(::nativeFree)
        view.networkRgb?.let(::nativeFree)
    }

    /** Pure, unit-tested. Even sizes keep the colour phase. */
    fun cropSize(width: Int, height: Int, pixelWidth: Int, pixelHeight: Int): Pair<Int, Int> {
        if (pixelWidth <= 0 || pixelHeight <= 0) return width to height
        val scale = maxOf(1, (width + pixelWidth / 8) / pixelWidth)
        return minOf(width, scale * pixelWidth) to minOf(height, scale * pixelHeight)
    }

    @JvmStatic private external fun nativeCopy(buffer: android.hardware.HardwareBuffer, width: Int, height: Int, block: Int, order: Int,
                                               sensorBlock: Int, black: Float, white: Float, rgb: Array<ByteBuffer?>?, noiseScale: Float): ByteBuffer?
    @JvmStatic private external fun nativeCopyRaw10(plane: ByteBuffer, rowStride: Int, width: Int, height: Int, block: Int, order: Int,
                                                    sensorBlock: Int, black: Float, white: Float, rgb: Array<ByteBuffer?>?, noiseScale: Float): ByteBuffer?
    @JvmStatic private external fun nativeAllocate(bytes: Long): ByteBuffer?
    @JvmStatic private external fun nativeFree(buffer: ByteBuffer)
}
