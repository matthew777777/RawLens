// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.opengl.GLES30.*
import android.util.Log
import kotlin.math.roundToInt

/** A viewfinder that can draw focus peaking into its own picture. */
interface PeakingSurface {
    /** What to draw; null = nothing. Any thread. */
    var peaking: PeakingRequest?
    /** False when this phone's GPU cannot do it; [FocusPeakingOverlayView] then draws its own. */
    val drawsPeaking: Boolean
}

/** [color] as 0xRRGGBB, the loupe in surface pixels with y down. */
data class PeakingRequest(val color: Int, val loupe: Loupe? = null) {
    /** The square around [cropX], [cropY] is drawn larger at [left], [top]. */
    data class Loupe(
        val cropX: Int, val cropY: Int, val cropW: Int, val cropH: Int,
        val left: Int, val top: Int, val width: Int, val height: Int, val radius: Float,
    ) {
        fun fits(w: Int, h: Int) = cropX >= 0 && cropY >= 0 && cropW > 4 && cropH > 4 && cropX + cropW <= w && cropY + cropH <= h &&
            left >= 0 && top >= 0 && width > 0 && height > 0 && left + width <= w && top + height <= h
    }
}

/** Numbers that the picture's noise sets, as in focus_peaking_jni.cpp. */
internal class PeakingNoise {
    /** Weakest edge that counts, and how much a lone dot is held back (0 = not at all). */
    var floor = FLOOR
        private set
    var strict = 0f
        private set
    private val histogram = IntArray(256)

    /** [values]: red bytes of RGBA pixels, brightness differences that are zero on flat areas and ramps. */
    fun update(values: java.nio.ByteBuffer, count: Int) {
        if (count < 64) { floor = FLOOR; strict = 0f; return }
        histogram.fill(0)
        for (i in 0 until count) histogram[values.get(i * 4).toInt() and 255]++
        var median = 0
        var below = histogram[0]
        while (below * 2 < count && median < 255) below += histogram[++median]
        val noise = median / (255f * 1.34898f)
        floor = FLOOR + ((noise - 0.012f) * 5.5f).coerceIn(0f, 0.32f)
        strict = ((noise - 0.006f) / 0.014f).coerceIn(0f, 1f)
    }

    companion object { const val FLOOR = 0.012f }
}

/**
 * Focus peaking in the viewfinder's own GL context, as the last step before a frame is shown. It reads the finished
 * picture from the framebuffer, so it works the same however the frame got there (zero-copy, Vulkan, CPU), and the
 * lines belong to the very frame they are drawn on. Same rules as the CPU version in focus_peaking_jni.cpp.
 *
 * GL thread only. Leaves the GL state as it was.
 */
internal class SurfacePeaking {
    private class Pass(val program: Int) {
        private val places = HashMap<String, Int>()
        fun at(name: String) = places.getOrPut(name) { glGetUniformLocation(program, name) }
    }

    /** One analysed part of the picture. */
    private class Area {
        var w = 0
        var h = 0
        /** Picture, cleaned brightness, edges, edges that go on. The last lines end up in the second one. */
        val textures = IntArray(4)
        val targets = IntArray(4)
        val noise = PeakingNoise()
        var noiseTexture = 0
        var noiseTarget = 0
        var noiseBuffer = 0
        var noiseW = 0
        var noiseH = 0
        var noiseAsked = false
    }

    private var passes: List<Pass>? = null
    private var vertexArray = 0
    private val whole = Area()
    private val loupe = Area()
    var failed = false
        private set

    /** Draws [request] over the picture in the window's framebuffer of [width] x [height] pixels. */
    fun draw(request: PeakingRequest, width: Int, height: Int) {
        if (failed || width < 16 || height < 16) return
        if (glGetError() != GL_NO_ERROR) return   // the picture itself has a problem; its own check reports it
        val viewport = IntArray(4)
        val old = IntArray(4)
        glGetIntegerv(GL_VIEWPORT, viewport, 0)
        glGetIntegerv(GL_CURRENT_PROGRAM, old, 0)
        glGetIntegerv(GL_ACTIVE_TEXTURE, old, 1)
        glActiveTexture(GL_TEXTURE0)
        glGetIntegerv(GL_TEXTURE_BINDING_2D, old, 2)
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, old, 3)
        try {
            val steps = passes ?: listOf(PeakingShaders.CLEAN, PeakingShaders.EDGES, PeakingShaders.GOES_ON, PeakingShaders.THICKEN,
                PeakingShaders.NOISE, PeakingShaders.SHOW).map { Pass(link(it)) }.also { passes = it }
            if (vertexArray == 0) IntArray(1).let { glGenVertexArrays(1, it, 0); vertexArray = it[0] }
            glBindVertexArray(vertexArray)
            glDisable(GL_BLEND)
            val inset = request.loupe?.takeIf { it.fits(width, height) }
            // Both copies come first, before any line is on the picture.
            copy(whole, 0, 0, width, height, LONG_EDGE)
            if (inset != null) copy(loupe, inset.cropX, height - inset.cropY - inset.cropH, inset.cropW, inset.cropH, LOUPE_EDGE)
            find(whole, steps)
            if (inset != null) find(loupe, steps)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glEnable(GL_BLEND)
            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)
            show(steps[5], whole, request.color, false, 0f, 0, 0, width, height)
            if (inset != null) show(steps[5], loupe, request.color, true, inset.radius, inset.left, height - inset.top - inset.height, inset.width, inset.height)
            val error = glGetError()
            check(error == GL_NO_ERROR) { "GL error 0x${error.toString(16)}" }
        } catch (failure: Exception) {
            failed = true
            Log.w("SurfacePeaking", "Focus peaking on the GPU does not work here; the overlay draws it", failure)
            var left = 8
            while (left-- > 0 && glGetError() != GL_NO_ERROR) Unit
        } finally {
            glDisable(GL_BLEND)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
            glBindVertexArray(old[3])
            glBindTexture(GL_TEXTURE_2D, old[2])
            glActiveTexture(old[1])
            glUseProgram(old[0])
            glViewport(viewport[0], viewport[1], viewport[2], viewport[3])
        }
    }

    /** The part at [x], [y] (y up) of the window as [area]'s picture, at most [edge] pixels long. */
    private fun copy(area: Area, x: Int, y: Int, w: Int, h: Int, edge: Int) {
        val scale = minOf(1f, edge.toFloat() / maxOf(w, h))
        size(area, (w * scale).roundToInt().coerceAtLeast(4), (h * scale).roundToInt().coerceAtLeast(4))
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0)
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, area.targets[0])
        glBlitFramebuffer(x, y, x + w, y + h, 0, 0, area.w, area.h, GL_COLOR_BUFFER_BIT, GL_LINEAR)
    }

    private fun find(area: Area, steps: List<Pass>) {
        readNoise(area)
        glViewport(0, 0, area.w, area.h)
        run(steps[0], area, 0, 1)
        run(steps[1], area, 1, 2) { glUniform1f(it.at("noiseFloor"), area.noise.floor) }
        run(steps[2], area, 2, 3) { glUniform1f(it.at("strict"), area.noise.strict) }
        run(steps[3], area, 3, 1)
        // The noise of this frame serves the next one: waiting for it now would hold up the picture.
        if (area.noiseW * area.noiseH < 64) return
        glViewport(0, 0, area.noiseW, area.noiseH)
        glBindFramebuffer(GL_FRAMEBUFFER, area.noiseTarget)
        glUseProgram(steps[4].program)
        glBindTexture(GL_TEXTURE_2D, area.textures[0])
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glBindBuffer(GL_PIXEL_PACK_BUFFER, area.noiseBuffer)
        glReadPixels(0, 0, area.noiseW, area.noiseH, GL_RGBA, GL_UNSIGNED_BYTE, 0)
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
        area.noiseAsked = true
    }

    private inline fun run(pass: Pass, area: Area, from: Int, to: Int, uniforms: (Pass) -> Unit = {}) {
        glBindFramebuffer(GL_FRAMEBUFFER, area.targets[to])
        glUseProgram(pass.program)
        uniforms(pass)
        glBindTexture(GL_TEXTURE_2D, area.textures[from])
        glDrawArrays(GL_TRIANGLES, 0, 3)
    }

    private fun readNoise(area: Area) {
        if (!area.noiseAsked) return
        area.noiseAsked = false
        val count = area.noiseW * area.noiseH
        glBindBuffer(GL_PIXEL_PACK_BUFFER, area.noiseBuffer)
        (glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, count * 4, GL_MAP_READ_BIT) as? java.nio.ByteBuffer)?.let {
            area.noise.update(it, count)
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER)
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
    }

    private fun show(pass: Pass, area: Area, color: Int, picture: Boolean, radius: Float, x: Int, y: Int, w: Int, h: Int) {
        glViewport(x, y, w, h)
        glUseProgram(pass.program)
        glUniform1i(pass.at("lines"), 0)
        glUniform1i(pass.at("picture"), 1)
        glUniform3f(pass.at("color"), (color shr 16 and 255) / 255f, (color shr 8 and 255) / 255f, (color and 255) / 255f)
        glUniform1i(pass.at("loupe"), if (picture) 1 else 0)
        glUniform4f(pass.at("box"), x.toFloat(), y.toFloat(), w.toFloat(), h.toFloat())
        glUniform1f(pass.at("radius"), radius)
        glActiveTexture(GL_TEXTURE1)
        val before = IntArray(1)
        glGetIntegerv(GL_TEXTURE_BINDING_2D, before, 0)
        glBindTexture(GL_TEXTURE_2D, area.textures[0])
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, area.textures[1])
        glDrawArrays(GL_TRIANGLES, 0, 3)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, before[0])
        glActiveTexture(GL_TEXTURE0)
    }

    private fun size(area: Area, w: Int, h: Int) {
        if (area.w == w && area.h == h) return
        drop(area)
        area.w = w
        area.h = h
        glGenTextures(4, area.textures, 0)
        glGenFramebuffers(4, area.targets, 0)
        for (i in 0..3) target(area.textures[i], area.targets[i], w, h)
        // Every ninth pixel, starting with the second.
        area.noiseW = (w + 7) / 9
        area.noiseH = (h + 7) / 9
        val id = IntArray(1)
        glGenTextures(1, id, 0); area.noiseTexture = id[0]
        glGenFramebuffers(1, id, 0); area.noiseTarget = id[0]
        target(area.noiseTexture, area.noiseTarget, area.noiseW, area.noiseH)
        glGenBuffers(1, id, 0); area.noiseBuffer = id[0]
        glBindBuffer(GL_PIXEL_PACK_BUFFER, area.noiseBuffer)
        glBufferData(GL_PIXEL_PACK_BUFFER, area.noiseW * area.noiseH * 4, null, GL_STREAM_READ)
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
    }

    private fun target(texture: Int, target: Int, w: Int, h: Int) {
        glBindTexture(GL_TEXTURE_2D, texture)
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindFramebuffer(GL_FRAMEBUFFER, target)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0)
        check(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) { "target $w x $h" }
    }

    private fun drop(area: Area) {
        if (area.w == 0) return
        glDeleteTextures(4, area.textures, 0)
        glDeleteFramebuffers(4, area.targets, 0)
        glDeleteTextures(1, intArrayOf(area.noiseTexture), 0)
        glDeleteFramebuffers(1, intArrayOf(area.noiseTarget), 0)
        glDeleteBuffers(1, intArrayOf(area.noiseBuffer), 0)
        area.w = 0
        area.h = 0
        area.noiseAsked = false
    }

    private fun link(fragment: String): Int {
        fun shader(type: Int, source: String): Int {
            val id = glCreateShader(type)
            glShaderSource(id, source)
            glCompileShader(id)
            val ok = IntArray(1)
            glGetShaderiv(id, GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { "shader: ${glGetShaderInfoLog(id)}" }
            return id
        }
        val v = shader(GL_VERTEX_SHADER, PeakingShaders.VERTEX)
        val f = shader(GL_FRAGMENT_SHADER, fragment)
        val id = glCreateProgram()
        glAttachShader(id, v)
        glAttachShader(id, f)
        glLinkProgram(id)
        glDeleteShader(v)
        glDeleteShader(f)
        val ok = IntArray(1)
        glGetProgramiv(id, GL_LINK_STATUS, ok, 0)
        check(ok[0] != 0) { "link: ${glGetProgramInfoLog(id)}" }
        return id
    }

    /** The context is about to go: free what is in it. */
    fun release() {
        drop(whole)
        drop(loupe)
        passes?.forEach { glDeleteProgram(it.program) }
        passes = null
        if (vertexArray != 0) glDeleteVertexArrays(1, intArrayOf(vertexArray), 0)
        vertexArray = 0
    }

    /** The context is gone already, and everything with it. */
    fun forget() {
        for (area in listOf(whole, loupe)) { area.w = 0; area.h = 0; area.noiseAsked = false }
        passes = null
        vertexArray = 0
    }

    private companion object {
        /** Same picture sizes as the CPU version. */
        const val LONG_EDGE = 640
        const val LOUPE_EDGE = 144
    }
}
