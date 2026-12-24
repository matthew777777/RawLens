// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.opengl.GLES30
import java.nio.ByteBuffer

/**
 * Undistorts a developed RGBA8 texture during JPEG readback ([ProfileLensDistortion]): the exact
 * rational model per pixel, Catmull-Rom sampling (bilinear for the gain map), rendered in strips
 * of [STRIP] rows straight into the caller's pixel buffer, so no second full-size texture exists.
 * The texture is in sensor orientation (EXIF carries rotation) and covers the calibration's frame
 * at any same-aspect size (binned, 50 MP, 2x SR). Must run on the owning EGL context.
 */
internal class LensWarpGl {
    private var program = 0
    private var stripTexture = 0
    private var stripFbo = 0
    private var stripWidth = 0

    /** Reads [width] x [height] of [source] warped by [cal] into [pixels] (RGBA8 rows, top first). */
    fun read(source: Int, width: Int, height: Int, cal: ProfileLensDistortion.Rational,
             cubic: Boolean, pixels: ByteBuffer) {
        ensureProgram()
        ensureStrip(width)
        val previousFbo = IntArray(1).also { GLES30.glGetIntegerv(GLES30.GL_FRAMEBUFFER_BINDING, it, 0) }[0]
        val viewport = IntArray(4).also { GLES30.glGetIntegerv(GLES30.GL_VIEWPORT, it, 0) }
        GLES30.glUseProgram(program)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, source)
        // Filtering is texture state: set what the warp needs, restore the owner's afterwards.
        val saved = intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER,
            GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T).map { name ->
            name to IntArray(1).also { GLES30.glGetTexParameteriv(GLES30.GL_TEXTURE_2D, name, it, 0) }[0]
        }
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        fun loc(name: String) = GLES30.glGetUniformLocation(program, name)
        GLES30.glUniform1i(loc("u_src"), 0)
        GLES30.glUniform2f(loc("u_size"), width.toFloat(), height.toFloat())
        GLES30.glUniform2f(loc("u_cal"), cal.width.toFloat(), cal.height.toFloat())
        GLES30.glUniform4f(loc("u_intr"), cal.fx.toFloat(), cal.fy.toFloat(), cal.cx.toFloat(), cal.cy.toFloat())
        val k = cal.k
        GLES30.glUniform4f(loc("u_kA"), k[0].toFloat(), k[1].toFloat(), k[2].toFloat(), k[3].toFloat())
        GLES30.glUniform4f(loc("u_kB"), k[4].toFloat(), k[5].toFloat(), k[6].toFloat(), k[7].toFloat())
        GLES30.glUniform1i(loc("u_cubic"), if (cubic) 1 else 0)
        val y0Loc = loc("u_y0")
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, stripFbo)
        GLES30.glPixelStorei(GLES30.GL_PACK_ALIGNMENT, 1)
        try {
            var y = 0
            while (y < height) {
                val rows = minOf(STRIP, height - y)
                GLES30.glViewport(0, 0, width, rows)
                GLES30.glUniform1f(y0Loc, y.toFloat())
                GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3)
                val slice = pixels.duplicate().apply { position(y * width * 4) }.slice()
                GLES30.glReadPixels(0, 0, width, rows, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, slice)
                y += rows
            }
            val error = GLES30.glGetError()
            check(error == GLES30.GL_NO_ERROR) { "lens warp readback failed: 0x${error.toString(16)}" }
        } finally {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, source)
            saved.forEach { (name, value) -> GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, name, value) }
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, previousFbo)
            GLES30.glViewport(viewport[0], viewport[1], viewport[2], viewport[3])
        }
    }

    private fun ensureStrip(width: Int) {
        if (stripTexture != 0 && stripWidth == width) return
        releaseStrip()
        stripTexture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, stripTexture)
        GLES30.glTexStorage2D(GLES30.GL_TEXTURE_2D, 1, GLES30.GL_RGBA8, width, STRIP)
        stripFbo = IntArray(1).also { GLES30.glGenFramebuffers(1, it, 0) }[0]
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, stripFbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D, stripTexture, 0)
        check(GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER) == GLES30.GL_FRAMEBUFFER_COMPLETE) {
            "lens warp strip framebuffer incomplete"
        }
        stripWidth = width
    }

    private fun releaseStrip() {
        if (stripFbo != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(stripFbo), 0)
        if (stripTexture != 0) GLES30.glDeleteTextures(1, intArrayOf(stripTexture), 0)
        stripFbo = 0; stripTexture = 0; stripWidth = 0
    }

    private fun ensureProgram() {
        if (program != 0) return
        fun compile(type: Int, src: String): Int {
            val s = GLES30.glCreateShader(type)
            GLES30.glShaderSource(s, src)
            GLES30.glCompileShader(s)
            val ok = IntArray(1).also { GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, it, 0) }[0]
            if (ok == 0) {
                val log = GLES30.glGetShaderInfoLog(s)
                GLES30.glDeleteShader(s)
                error("lens warp shader: $log")
            }
            return s
        }
        val v = compile(GLES30.GL_VERTEX_SHADER, VERTEX)
        val f = compile(GLES30.GL_FRAGMENT_SHADER, FRAGMENT)
        val p = GLES30.glCreateProgram()
        GLES30.glAttachShader(p, v); GLES30.glAttachShader(p, f); GLES30.glLinkProgram(p)
        GLES30.glDeleteShader(v); GLES30.glDeleteShader(f)
        val ok = IntArray(1).also { GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, it, 0) }[0]
        if (ok == 0) {
            val log = GLES30.glGetProgramInfoLog(p)
            GLES30.glDeleteProgram(p)
            error("lens warp link: $log")
        }
        program = p
    }

    fun close() {
        releaseStrip()
        if (program != 0) GLES30.glDeleteProgram(program)
        program = 0
    }

    companion object {
        private const val STRIP = 128

        private const val VERTEX = "#version 300 es\n" +
            "void main() { vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);" +
            " gl_Position = vec4(p, 0.0, 1.0); }"

        /** rawr LensDistortion sourceUv: corrected UV -> distorted UV, calibration pixel units. */
        private val FRAGMENT = """#version 300 es
precision highp float;
uniform highp sampler2D u_src;
uniform vec2 u_size;
uniform float u_y0;
uniform vec2 u_cal;
uniform vec4 u_intr;
uniform vec4 u_kA;
uniform vec4 u_kB;
uniform int u_cubic;
out vec4 o;
vec2 sourceUv(vec2 uv) {
    vec2 n = (uv * u_cal - 0.5 - u_intr.zw) / u_intr.xy;
    float r2 = dot(n, n);
    float radial = (1.0 + r2 * (u_kA.x + r2 * (u_kA.y + r2 * u_kB.x))) /
                   (1.0 + r2 * (u_kB.y + r2 * (u_kB.z + r2 * u_kB.w)));
    vec2 d = n * radial + vec2(2.0 * u_kA.z * n.x * n.y + u_kA.w * (r2 + 2.0 * n.x * n.x),
                               u_kA.z * (r2 + 2.0 * n.y * n.y) + 2.0 * u_kA.w * n.x * n.y);
    return (u_intr.zw + d * u_intr.xy + 0.5) / u_cal;
}
vec4 catmullRom(vec2 uv) {
    vec2 sp = uv * u_size;
    vec2 tp = floor(sp - 0.5) + 0.5;
    vec2 f = sp - tp;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 t0 = (tp - 1.0) / u_size;
    vec2 t3 = (tp + 2.0) / u_size;
    vec2 t12 = (tp + w2 / w12) / u_size;
    vec4 c = texture(u_src, vec2(t0.x, t0.y)) * w0.x * w0.y
           + texture(u_src, vec2(t12.x, t0.y)) * w12.x * w0.y
           + texture(u_src, vec2(t3.x, t0.y)) * w3.x * w0.y
           + texture(u_src, vec2(t0.x, t12.y)) * w0.x * w12.y
           + texture(u_src, vec2(t12.x, t12.y)) * w12.x * w12.y
           + texture(u_src, vec2(t3.x, t12.y)) * w3.x * w12.y
           + texture(u_src, vec2(t0.x, t3.y)) * w0.x * w3.y
           + texture(u_src, vec2(t12.x, t3.y)) * w12.x * w3.y
           + texture(u_src, vec2(t3.x, t3.y)) * w3.x * w3.y;
    return clamp(c, 0.0, 1.0);
}
void main() {
    vec2 uv = vec2(gl_FragCoord.x, gl_FragCoord.y + u_y0) / u_size;
    vec2 s = sourceUv(uv);
    o = u_cubic != 0 ? catmullRom(s) : texture(u_src, s);
}
"""
    }
}
