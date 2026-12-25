// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.opengl.GLES20
import android.opengl.GLES30
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs

/**
 * First pass of the two-pass RAW viewfinder without Vulkan: GLES reads the camera's own rows as a storage buffer
 * and draws one normalized quad per texel (RGBA16F: R, Gr, Gb, B), the picture vf_superpixel_linear exports.
 * For Adreno 830, whose Vulkan driver refuses every RAW buffer while its GLES reads them exactly.
 * GL worker only. The caller keeps the camera buffer until glFinish.
 */
internal class GlesRawPlane {
    class Input(
        val width: Int, val height: Int, val left: Int, val top: Int, val step: Int, val pitch: Int, val raw10: Boolean,
        val channels: IntArray, val levels: FloatArray, val white: Float
    ) {
        /** The rule of samplesPairs in vf_vulkan_vf_viewfinder.inc: average two neighbouring quads. */
        val pairs: Boolean get() = step >= 4 && (left or step or (if (raw10) 0 else pitch)) and 3 == 0
    }

    /** This phone cannot do it, or read something else than the CPU did. */
    var refused = false
        private set
    /** Draws since the program was built; the caller's crash marker waits for some of them. */
    var draws = 0
        private set
    private var program = 0
    private var target = 0
    private var framebuffer = 0
    private var targetWidth = 0
    private var targetHeight = 0
    private var checksLeft = CHECKS
    private var checkIn = 0
    /** The picture is still compared with the CPU's rows. */
    val checking get() = checksLeft > 0

    /** The texture with [input]'s picture, or 0. [rows]: the same buffer as the CPU sees it. */
    fun draw(buffer: android.hardware.HardwareBuffer, bytes: Long, input: Input, rows: ByteBuffer?): Int {
        if (refused) return 0
        try {
            while (GLES20.glGetError() != GLES20.GL_NO_ERROR) Unit
            if (!VfEglImport.bindRawBuffer(buffer, bytes)) return refuse("no storage buffer with this reader")
            if (program == 0) program = build()
            if (!prepareTarget(input.width, input.height)) return refuse("no RGBA16F target")
            GLES20.glUseProgram(program)
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glViewport(0, 0, input.width, input.height)
            fun at(name: String) = GLES20.glGetUniformLocation(program, name)
            GLES20.glUniform2i(at("u_quadBase"), input.left, input.top)
            GLES20.glUniform2i(at("u_frameSize"), input.width, input.height)
            GLES20.glUniform1i(at("u_step"), input.step)
            GLES20.glUniform1i(at("u_pitch"), input.pitch)
            GLES20.glUniform1i(at("u_raw10"), if (input.raw10) 1 else 0)
            GLES20.glUniform1i(at("u_pairs"), if (input.pairs) 1 else 0)
            GLES20.glUniform4iv(at("u_chans"), 1, input.channels, 0)
            val (black, den) = VfLevels.toFixedQ6(input.levels, input.white)
            GLES20.glUniform4iv(at("u_blackQ"), 1, black, 0)
            GLES20.glUniform4iv(at("u_denQ"), 1, den, 0)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3)
            val error = GLES20.glGetError()
            if (error != GLES20.GL_NO_ERROR) return refuse("GL 0x${error.toString(16)}")
            if (checksLeft > 0 && checkIn-- <= 0) when (check(input, rows)) {
                Verdict.SAME -> if (--checksLeft == 0) Log.i(TAG, "VF RAW through GLES verified (${input.width}x${input.height})")
                Verdict.FLAT -> checkIn = RECHECK_FRAMES
                Verdict.DIFFERENT -> return refuse("differs from the CPU's reading")
            }
            draws++
            return target
        } catch (failure: Exception) {
            return refuse(failure.toString())
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        }
    }

    fun refuse(why: String): Int {
        refused = true
        Log.w(TAG, "VF RAW through GLES not possible here ($why)")
        return 0
    }

    private fun build(): Int {
        fun shader(type: Int, source: String): Int {
            val id = GLES20.glCreateShader(type)
            GLES20.glShaderSource(id, source); GLES20.glCompileShader(id)
            val status = IntArray(1); GLES20.glGetShaderiv(id, GLES20.GL_COMPILE_STATUS, status, 0)
            check(status[0] != 0) { GLES20.glGetShaderInfoLog(id) }
            return id
        }
        val vertex = shader(GLES20.GL_VERTEX_SHADER, VERTEX)
        val fragment = shader(GLES20.GL_FRAGMENT_SHADER, VfGpuImport.rawPlaneFragmentShader())
        val id = GLES20.glCreateProgram()
        GLES20.glAttachShader(id, vertex); GLES20.glAttachShader(id, fragment); GLES20.glLinkProgram(id)
        GLES20.glDeleteShader(vertex); GLES20.glDeleteShader(fragment)
        val linked = IntArray(1); GLES20.glGetProgramiv(id, GLES20.GL_LINK_STATUS, linked, 0)
        check(linked[0] != 0) { GLES20.glGetProgramInfoLog(id) }
        return id
    }

    /** Leaves the framebuffer bound. */
    private fun prepareTarget(width: Int, height: Int): Boolean {
        val ids = IntArray(1)
        if (framebuffer == 0) { GLES20.glGenFramebuffers(1, ids, 0); framebuffer = ids[0] }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, framebuffer)
        if (target != 0 && targetWidth == width && targetHeight == height) return true
        if (target != 0) GLES20.glDeleteTextures(1, intArrayOf(target), 0)
        GLES20.glGenTextures(1, ids, 0); target = ids[0]
        targetWidth = width; targetHeight = height
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, target)
        GLES30.glTexStorage2D(GLES20.GL_TEXTURE_2D, 1, GLES30.GL_RGBA16F, width, height)
        for ((name, value) in listOf(GLES20.GL_TEXTURE_MIN_FILTER to GLES20.GL_LINEAR, GLES20.GL_TEXTURE_MAG_FILTER to GLES20.GL_LINEAR,
            GLES20.GL_TEXTURE_WRAP_S to GLES20.GL_CLAMP_TO_EDGE, GLES20.GL_TEXTURE_WRAP_T to GLES20.GL_CLAMP_TO_EDGE)) {
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, name, value)
        }
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, target, 0)
        return GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) == GLES20.GL_FRAMEBUFFER_COMPLETE
    }

    /** A few whole rows of the target against the CPU's reading. Numbers, not brightness: also right in the dark. */
    private fun check(input: Input, rows: ByteBuffer?): Verdict {
        if (rows == null) return Verdict.DIFFERENT
        val got = ByteBuffer.allocateDirect(input.width * 16).order(ByteOrder.nativeOrder()).asFloatBuffer()
        var result = Verdict.FLAT
        for (part in 1..CHECK_ROWS) {
            val y = input.height * part / (CHECK_ROWS + 1)
            got.clear()
            GLES20.glReadPixels(0, y, input.width, 1, GLES20.GL_RGBA, GLES20.GL_FLOAT, got)
            if (GLES20.glGetError() != GLES20.GL_NO_ERROR) return Verdict.DIFFERENT
            when (compare(got, expectedRow(rows, input, y))) {
                Verdict.DIFFERENT -> return Verdict.DIFFERENT
                Verdict.SAME -> result = Verdict.SAME
                Verdict.FLAT -> Unit
            }
        }
        return result
    }

    fun close() {
        if (program != 0) GLES20.glDeleteProgram(program)
        if (target != 0) GLES20.glDeleteTextures(1, intArrayOf(target), 0)
        if (framebuffer != 0) GLES20.glDeleteFramebuffers(1, intArrayOf(framebuffer), 0)
        program = 0; target = 0; framebuffer = 0; targetWidth = 0; targetHeight = 0
        draws = 0; checksLeft = CHECKS; checkIn = 0
    }

    internal enum class Verdict { SAME, FLAT, DIFFERENT }

    companion object {
        private const val TAG = "RawViewfinder"
        private const val CHECKS = 3
        private const val CHECK_ROWS = 5
        private const val RECHECK_FRAMES = 30
        /** Fewer different values than this in a row prove nothing. */
        private const val TELLING_VALUES = 12

        private const val VERTEX = "#version 310 es\nout highp vec2 tex;\n" +
            "void main() { tex = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(tex * 2.0 - 1.0, 0.0, 1.0); }"

        private fun code(rows: ByteBuffer, input: Input, x: Int, y: Int): Int {
            fun byte(at: Int) = rows.get(at).toInt() and 255
            if (!input.raw10) {
                val at = (y * input.pitch + x) * 2
                return byte(at) or (byte(at + 1) shl 8)
            }
            val group = y * input.pitch + x / 4 * 5
            return (byte(group + x % 4) shl 2) or (byte(group + 4) shr (x % 4 * 2) and 3)
        }

        /** Row [y] of the picture, computed from the little-endian camera [rows]. */
        internal fun expectedRow(rows: ByteBuffer, input: Input, y: Int): FloatArray {
            val (black, den) = VfLevels.toFixedQ6(input.levels, input.white)
            val out = FloatArray(input.width * 4)
            for (i in 0 until input.width) for (c in 0..3) {
                val site = input.channels[c]
                val x = input.left + i * input.step + (site and 1)
                val line = input.top + y * input.step + (site shr 1)
                val sum = if (input.pairs) (code(rows, input, x, line) + code(rows, input, x + 2, line)) * 32 else code(rows, input, x, line) * 64
                out[i * 4 + c] = ((sum - black[site]).toFloat() / den[site]).coerceIn(0f, 1f)
            }
            return out
        }

        internal fun compare(got: FloatBuffer, want: FloatArray): Verdict {
            for (i in want.indices) {
                // Half floats keep 11 bits; one sensor code is above this for 10 to 12 bit RAW.
                if (!(abs(got.get(i) - want[i]) <= 1e-4f + want[i] * 1e-3f)) return Verdict.DIFFERENT
            }
            return if (want.toHashSet().size < TELLING_VALUES) Verdict.FLAT else Verdict.SAME
        }
    }
}
