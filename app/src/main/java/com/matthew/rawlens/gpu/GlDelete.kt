// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.opengl.GLES20
import android.opengl.GLES30
import android.util.Log

/** The GPU lost the work it was given; the GL context it belongs to is of no use any more. */
internal class GpuHungException : RuntimeException("the GPU does not answer")

/**
 * Careful GL for PowerVR phones; on every other GPU these are the plain calls.
 *
 * On a Pixel 10 (Android 16, Test Lab 2026-12-26) the GPU firmware crashed (FW_PAGEFAULT) while a photo was developed, about once in
 * three photos. Other contexts went on, but the one used here never finished: glDeleteTextures and every later wait blocked for good,
 * and no photo was saved any more. So the GPU gets one piece of work at a time, nothing is deleted while it works, and when it stops
 * answering the context is left behind untouched ([hung]) and the photo is developed again in a new one.
 */
internal object GlDelete {
    @Volatile private var careful: Boolean? = null

    /** This thread's context is lost: no more GL calls on it. */
    private val lost = ThreadLocal<Boolean>()
    val hung: Boolean get() = lost.get() == true
    fun newContext() = lost.remove()

    fun isCareful(renderer: String?): Boolean = renderer != null && renderer.contains("PowerVR", ignoreCase = true)

    private fun needed(): Boolean = careful ?: GLES20.glGetString(GLES20.GL_RENDERER)?.let { isCareful(it) }?.also { careful = it } ?: false

    /** Waits until the GPU is done; false when it does not answer. */
    private fun idle(): Boolean {
        if (hung) return false
        val fence = GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        if (fence == 0L) return true
        val end = System.nanoTime() + LIMIT_NS
        var state: Int
        do state = GLES30.glClientWaitSync(fence, GLES30.GL_SYNC_FLUSH_COMMANDS_BIT, SLICE_NS)
        while (state == GLES30.GL_TIMEOUT_EXPIRED && System.nanoTime() < end)
        if (state == GLES30.GL_TIMEOUT_EXPIRED) {
            Log.w("RawLensDevelop", "GPU does not answer for ${LIMIT_NS / 1_000_000_000} s, context given up")
            lost.set(true)
            return false
        }
        GLES30.glDeleteSync(fence)
        return true
    }

    /** Between two pieces of work: hands the first to the GPU, and on PowerVR waits for it. */
    fun submit() {
        if (!needed()) GLES20.glFlush() else if (!idle()) throw GpuHungException()
    }

    fun textures(count: Int, ids: IntArray, offset: Int) { if (!needed() || idle()) GLES20.glDeleteTextures(count, ids, offset) }
    fun buffers(count: Int, ids: IntArray, offset: Int) { if (!needed() || idle()) GLES20.glDeleteBuffers(count, ids, offset) }

    private const val SLICE_NS = 100_000_000L
    private const val LIMIT_NS = 4_000_000_000L
}
