// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.media.ImageReader
import android.media.ImageWriter
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.util.Log
import android.view.Surface
import java.nio.ByteBuffer

/**
 * Motorola Signature, whole sensor in 14-bit: the camera only makes these frames for a RAW output of twice the size each way, and
 * writes them without gaps into the first quarter of it. Each is copied into an ordinary [width] x [height] frame for [target], with its
 * own time stamp, so the recorders, the viewfinder and the GPU see a normal camera. RawLens Probe measured 3.6 ms per copy at 30 fps
 * and no lost frame (2026-12-26). The big buffers are 96 MB each, so only a few are held.
 */
internal class PackedFrames(private val width: Int, private val height: Int, target: Surface) : AutoCloseable {
    private val thread = HandlerThread("PackedFrames", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val writer = ImageWriter.newInstance(target, WRITER_IMAGES, ImageFormat.RAW_SENSOR)
    private val reader = ImageReader.newInstance(width * 2, height * 2, ImageFormat.RAW_SENSOR, CAMERA_IMAGES, RawSizePreferenceStore.VENDOR_READER_USAGE)
    @Volatile private var closed = false
    private var lost = 0
    val surface: Surface get() = reader.surface

    init {
        reader.setOnImageAvailableListener({ r ->
            while (true) {
                val image = runCatching { r.acquireNextImage() }.getOrNull() ?: break
                try {
                    // May wait for the recorder to give a frame back; closing the writer ends that.
                    if (!closed) writer.dequeueInputImage().let { out ->
                        try {
                            val from = image.planes[0]; val to = out.planes[0]
                            copy(from.buffer, to.buffer, width * 2, to.rowStride, height)
                            out.timestamp = image.timestamp
                            writer.queueInputImage(out)
                        } catch (e: Exception) { runCatching { out.close() }; throw e }
                    }
                } catch (e: Exception) {
                    if (lost++ % 30 == 0) Log.w("PackedFrames", "frame not copied (${lost}): $e")
                } finally { image.close() }
            }
        }, Handler(thread.looper))
    }

    override fun close() {
        if (closed) return
        closed = true
        runCatching { reader.setOnImageAvailableListener(null, null) }
        thread.quitSafely()
        runCatching { thread.join(1000) }
        runCatching { writer.close() }
        runCatching { reader.close() }
    }

    companion object {
        private const val CAMERA_IMAGES = 4
        private const val WRITER_IMAGES = 3

        /** Pure: [rows] rows of [row] bytes that follow each other in [from], [stride] bytes apart in [to]. */
        fun copy(from: ByteBuffer, to: ByteBuffer, row: Int, stride: Int, rows: Int) {
            val source = from.duplicate(); val target = to.duplicate()
            require(stride >= row && source.capacity() >= row.toLong() * rows && target.capacity() >= stride.toLong() * (rows - 1) + row) { "Packed frame does not fit" }
            if (stride == row) { source.position(0).limit(row * rows); target.position(0); target.put(source); return }
            for (y in 0 until rows) {
                source.limit((y + 1) * row).position(y * row)
                target.position(y * stride); target.put(source)
            }
        }
    }
}
