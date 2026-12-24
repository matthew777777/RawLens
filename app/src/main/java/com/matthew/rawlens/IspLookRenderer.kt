// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES30 as GL
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
import android.view.Surface
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.ln

/** Everything the ISP viewfinder shader needs besides the camera frame. Immutable. */
internal class IspLook(
    /** Row-major, decoded ISP value -> scene, at EV 0 and ISP gain 1. */
    val matrix: FloatArray,
    /** [IspLookFit.table]. */
    val inverse: FloatArray,
    /** RAW preview mode: Reinhard instead of the tone LUT, no exposure correction. */
    val raw: Boolean,
    val tone: JpegOutputSettings,
    val ltm: Ltm.Field?,
    /** Guide geometry of the RAW frames: aspect, and pixels of the LTM frame per unit of uv. */
    val guideW: Int, val guideH: Int
)

/** Sensor exposure of recent frames, log2(ns * ISO), and what the ISP added on top. */
internal class FrameExposures(private val size: Int = 24) {
    private val stamp = LongArray(size)
    private val sensor = FloatArray(size)
    private val boost = FloatArray(size)
    private var next = 0
    private var count = 0

    @Synchronized fun add(timestampNs: Long, exposureNs: Long, iso: Int, boostPercent: Int) {
        if (exposureNs <= 0 || iso <= 0) return
        stamp[next] = timestampNs
        sensor[next] = log2(exposureNs.toFloat() * iso)
        boost[next] = log2(boostPercent.coerceAtLeast(1) / 100f)
        next = (next + 1) % size
        if (count < size) count++
    }

    /** (sensor, boost) of the frame at [timestampNs], else of the newest one; null before any. */
    @Synchronized fun at(timestampNs: Long): Pair<Float, Float>? {
        if (count == 0) return null
        var best = (next + size - 1) % size
        for (i in 0 until count) if (abs(stamp[i] - timestampNs) < SAME_FRAME_NS) best = i
        return sensor[best] to boost[best]
    }

    companion object {
        const val SAME_FRAME_NS = 2_000_000L
        private fun log2(v: Float) = ln(v) / ln(2f)
    }
}

/**
 * Draws the ISP's preview stream with the RawLens look: one pass, straight to the screen.
 *
 * Camera -> SurfaceTexture -> undo the ISP curve, 3x3 matrix, LTM gain, tone LUT, photo LUT -> window.
 * Next to it each frame is point-sampled into a tiny ring, so the few RAW frames of [BguViewfinder]
 * can be compared with the very same picture ([pixels]).
 * Everything GL runs on its own thread; public calls may come from any other.
 */
internal class IspLookRenderer(
    private val cacheDir: File?,
    width: Int, height: Int,
    private val rotation: Int,
    private val mirrored: Boolean,
    private val window: () -> Surface?,
    private val viewSize: () -> Pair<Int, Int>,
    private val events: Events
) {
    interface Events {
        fun onDrawn(timestampNs: Long, drawMs: Float)
        fun onContentRect(geometry: VfContentGeometry)
        fun onFailed(reason: String)
    }

    private val thread = HandlerThread("IspVf", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    private val frames = AtomicInteger()
    private val texture = SurfaceTexture(false).apply {
        setDefaultBufferSize(width, height)
        setOnFrameAvailableListener({ frames.incrementAndGet(); onFrame() }, handler)
    }
    /** Camera target. */
    val surface = Surface(texture)

    @Volatile private var look: IspLook? = null
    @Volatile private var targetEv = 0f
    @Volatile private var photoLut: PhotoLutLook? = null
    @Volatile private var distortion: ProfileLensDistortion.Rational? = null
    @Volatile private var closed = false
    private val exposures = FrameExposures()

    // GL thread from here.
    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var config: EGLConfig? = null
    private var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
    private var windowSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var windowMisses = 0
    private var failed = false
    private var camera = 0
    private var mesh: IspMesh? = null
    private var probe: IspProbe? = null
    private var program = 0
    private var uniforms: Map<String, Int> = emptyMap()
    private var inverse = 0
    private var ltmGrid = 0
    private var ltmCurve = 0
    private var uploadedInverse: FloatArray? = null
    private var uploadedLtm: Ltm.Field? = null
    private var ltmKey = 0L
    private val luts = VfToneLutGl(cacheDir)
    private var requestedTone: JpegOutputSettings? = null
    private val photo = PhotoLutGl()
    private var shownEv = Float.NaN
    private var contentRect = Rect()
    private var contentKey = 0L

    init {
        handler.post { guarded("init") { start() } }
    }

    // ------------------------------------------------------------- inputs

    /** [evScene]: wanted EV plus log2 sensor exposure of the RAW frame it was metered on. */
    fun show(look: IspLook, evScene: Float) { this.look = look; targetEv = evScene }
    fun setEv(evScene: Float) { targetEv = evScene }
    fun setPhotoLut(lut: PhotoLutLook?) { photoLut = lut }
    fun setLensDistortion(cal: ProfileLensDistortion.Rational?) { distortion = cal }
    fun addExposure(timestampNs: Long, exposureNs: Long, iso: Int, boostPercent: Int) =
        exposures.add(timestampNs, exposureNs, iso, boostPercent)
    fun exposureAt(timestampNs: Long): Pair<Float, Float>? = exposures.at(timestampNs)

    private class Wanted(val timestampNs: Long, val w: Int, val h: Int, val guideW: Int, val guideH: Int) {
        val done = CountDownLatch(1)
        var pixels: FloatArray? = null
    }
    private var wanted: Wanted? = null

    /**
     * The ISP frame taken together with a RAW frame, planar 0..1 at the RAW sample points
     * ([BguGeometry.LOW_DF] guide texels apart). Waits for it a little; null when it never came.
     */
    fun pixels(timestampNs: Long, w: Int, h: Int, guideW: Int, guideH: Int): FloatArray? {
        val want = Wanted(timestampNs, w, h, guideW, guideH)
        if (closed || !handler.post { wanted = want; guarded("pair") { serve() } }) return null
        want.done.await(PAIR_WAIT_MS, TimeUnit.MILLISECONDS)
        return want.pixels
    }

    /** The screen surface goes away or changes: let go of it before returning. */
    fun releaseWindow() {
        if (closed) return
        val done = CountDownLatch(1)
        if (handler.post { dropWindow(); done.countDown() }) done.await(500, TimeUnit.MILLISECONDS)
    }

    /**
     * Ends drawing at once, so another renderer may take the window. The camera may still hold a
     * buffer for a moment: its queue goes last.
     */
    fun close() {
        if (closed) return
        releaseWindow()
        closed = true
        handler.postDelayed({
            destroy()
            surface.release()
            texture.release()
            thread.quitSafely()
        }, CLOSE_DELAY_MS)
    }

    // ----------------------------------------------------------- GL thread

    private inline fun guarded(step: String, block: () -> Unit) {
        if (failed) return
        try {
            block()
        } catch (e: Exception) {
            failed = true
            events.onFailed("isp-$step: ${e.message}")
        }
    }

    private fun start() {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize" }
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(EGL14.eglChooseConfig(display, intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, 0x0040, // ES3
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT or EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE), 0, configs, 0, 1, count, 0) && count[0] > 0) { "no config" }
        config = configs[0]
        context = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT, vfContextAttribs(display, 3), 0)
        check(context != EGL14.EGL_NO_CONTEXT) { "no context" }
        // Keeps the context, and with it the camera queue, going while no screen surface exists.
        pbuffer = EGL14.eglCreatePbufferSurface(display, config,
            intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        check(EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) { "makeCurrent" }

        val ids = IntArray(4)
        GL.glGenTextures(4, ids, 0)
        camera = ids[0]; inverse = ids[1]; ltmGrid = ids[2]; ltmCurve = ids[3]
        texture.attachToGLContext(camera)
        filter(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, camera, GL.GL_LINEAR)
        filter(GL.GL_TEXTURE_2D, inverse, GL.GL_LINEAR)
        filter(GL.GL_TEXTURE_3D, ltmGrid, GL.GL_LINEAR)
        filter(GL.GL_TEXTURE_2D, ltmCurve, GL.GL_NEAREST)

        program = BguGlSlice.link(BguSlice.vertexShader(), IspLookShader.fragment())
        uniforms = IspLookShader.UNIFORMS.associateWith { GL.glGetUniformLocation(program, it) }
        mesh = IspMesh(program)
        probe = IspProbe()
        GL.glDisable(GL.GL_DITHER)
    }

    private fun filter(target: Int, id: Int, mode: Int) {
        GL.glBindTexture(target, id)
        GL.glTexParameteri(target, GL.GL_TEXTURE_MIN_FILTER, mode)
        GL.glTexParameteri(target, GL.GL_TEXTURE_MAG_FILTER, mode)
        GL.glTexParameteri(target, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(target, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        if (target == GL.GL_TEXTURE_3D) GL.glTexParameteri(target, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)
    }

    private fun onFrame() {
        if (closed) return
        val queued = frames.getAndSet(0)
        if (queued == 0) return
        guarded("frame") {
            GL.glActiveTexture(GL.GL_TEXTURE0)
            // Older queued frames are only passed on, never drawn: no lag builds up.
            repeat(queued) { texture.updateTexImage() }
            val timestamp = texture.timestamp
            val look = look
            if (look != null || wanted != null) {
                val w = wanted
                val gw = w?.guideW ?: look!!.guideW
                val gh = w?.guideH ?: look!!.guideH
                probe?.sample(camera, timestamp, gw, gh)
                serve()
            }
            if (look != null) draw(look, timestamp)
        }
    }

    private fun serve() {
        val want = wanted ?: return
        want.pixels = probe?.read(want.timestampNs, want.w, want.h) ?: return
        wanted = null
        want.done.countDown()
    }

    private fun ensureWindow(): Boolean {
        if (windowSurface != EGL14.EGL_NO_SURFACE) return true
        val target = window()?.takeIf { it.isValid } ?: return false
        val fresh = try {
            EGL14.eglCreateWindowSurface(display, config, target, intArrayOf(EGL14.EGL_NONE), 0)
        } catch (_: Exception) {
            EGL14.EGL_NO_SURFACE
        }
        if (fresh == null || fresh == EGL14.EGL_NO_SURFACE || !EGL14.eglMakeCurrent(display, fresh, fresh, context)) {
            EGL14.eglGetError()
            if (fresh != null && fresh != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, fresh)
            EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)
            // The renderer that had the window before may need a moment to let go.
            check(++windowMisses < MAX_WINDOW_MISSES) { "no window surface" }
            return false
        }
        windowMisses = 0
        windowSurface = fresh
        // Never wait for the display: the next camera frame would be late too.
        EGL14.eglSwapInterval(display, 1)
        target.hintCameraFrameRate()
        return true
    }

    private fun dropWindow() {
        if (windowSurface == EGL14.EGL_NO_SURFACE) return
        EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)
        EGL14.eglDestroySurface(display, windowSurface)
        windowSurface = EGL14.EGL_NO_SURFACE
    }

    private fun draw(look: IspLook, timestamp: Long) {
        if (!ensureWindow()) return
        val t0 = SystemClock.elapsedRealtimeNanos()
        if (requestedTone !== look.tone) { luts.request(look.tone); requestedTone = look.tone }
        GL.glUseProgram(program)
        // Before the first tone LUT is baked there is nothing right to show.
        if (!luts.bind(program, LUT_UNIT, es3 = true) && !look.raw) return
        val (viewW, viewH) = viewSize()
        val size = eglWindowSize(display, windowSurface) ?: (viewW to viewH)
        if (size.first <= 0 || size.second <= 0) return
        reportContent(look, viewW, viewH)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        // The picture covers the whole window: nothing old has to be loaded into the tiles.
        GL.glInvalidateFramebuffer(GL.GL_FRAMEBUFFER, 1, intArrayOf(GL.GL_COLOR), 0)
        val fit = VfAspectFit.fill(size.first, size.second, look.guideW, look.guideH, rotation)
        GL.glViewport(fit[0], fit[1], fit[2], fit[3])
        bind(GL.GL_TEXTURE0, GLES11Ext.GL_TEXTURE_EXTERNAL_OES, camera)
        uploadInverse(look.inverse)
        bind(GL.GL_TEXTURE0 + INVERSE_UNIT, GL.GL_TEXTURE_2D, inverse)
        uploadLtm(look.ltm)
        bind(GL.GL_TEXTURE0 + LTM_UNIT, GL.GL_TEXTURE_3D, ltmGrid)
        bind(GL.GL_TEXTURE0 + CURVE_UNIT, GL.GL_TEXTURE_2D, ltmCurve)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        u("u_isp") { GL.glUniform1i(it, 0) }
        u("u_inverse") { GL.glUniform1i(it, INVERSE_UNIT) }
        u("u_ltm_ab") { GL.glUniform1i(it, LTM_UNIT) }
        u("u_ltm_curve") { GL.glUniform1i(it, CURVE_UNIT) }
        // glUniformMatrix is column-major; ES3 may transpose for us.
        u("u_matrix") { GL.glUniformMatrix3fv(it, 1, true, look.matrix, 0) }
        u("u_gain") { GL.glUniform1f(it, Math.pow(2.0, frameEv(look, timestamp).toDouble()).toFloat()) }
        val ltm = look.ltm?.takeIf { it.active && !look.raw }
        u("u_mode") { GL.glUniform1i(it, if (look.raw) 0 else if (ltm == null) 1 else 2) }
        if (ltm != null) {
            u("u_ltm_scale") { GL.glUniform2f(it, 1f / (ltm.cell * ltm.width), 1f / (ltm.cell * ltm.height)) }
            u("u_lowSize") { GL.glUniform2f(it, look.guideW / BguGeometry.LOW_DF.toFloat(), look.guideH / BguGeometry.LOW_DF.toFloat()) }
        }
        photo.bind(program, photoLut)
        mesh!!.draw(rotation, mirrored, distortion)
        val swapped = EGL14.eglSwapBuffers(display, windowSurface)
        if (!swapped) {
            EGL14.eglGetError()
            dropWindow() // a surface race; the next frame makes a new one
            check(++windowMisses < MAX_WINDOW_MISSES) { "swap" }
            return
        }
        events.onDrawn(timestamp, (SystemClock.elapsedRealtimeNanos() - t0) / 1e6f)
    }

    /**
     * EV for this very frame. The wanted brightness belongs to the scene and glides; what the sensor
     * and the ISP did to this frame is taken off exactly, so an auto exposure step never flashes.
     */
    private fun frameEv(look: IspLook, timestamp: Long): Float {
        val (sensor, boost) = exposures.at(timestamp) ?: (0f to 0f)
        if (look.raw) return -boost
        val target = targetEv
        shownEv = if (!shownEv.isFinite() || abs(target - shownEv) > 6f) target else shownEv + (target - shownEv) * EV_EASE
        return (shownEv - sensor).coerceIn(-12f, 12f) - boost
    }

    private fun reportContent(look: IspLook, viewW: Int, viewH: Int) {
        if (viewW <= 0 || viewH <= 0) return
        val key = (viewW.toLong() shl 48) or (viewH.toLong() shl 32) or (look.guideW.toLong() shl 16) or look.guideH.toLong()
        if (key == contentKey) return
        contentKey = key
        val f = VfAspectFit.fill(viewW, viewH, look.guideW, look.guideH, rotation)
        val rect = Rect(f[0], f[1], f[0] + f[2], f[1] + f[3])
        if (rect == contentRect) return
        contentRect = rect
        events.onContentRect(VfContentGeometry(Rect(rect), look.guideW, look.guideH, rotation))
    }

    private fun u(name: String, set: (Int) -> Unit) {
        val at = uniforms[name] ?: -1
        if (at >= 0) set(at)
    }

    private fun bind(unit: Int, target: Int, id: Int) {
        GL.glActiveTexture(unit)
        GL.glBindTexture(target, id)
    }

    private fun uploadInverse(table: FloatArray) {
        if (table === uploadedInverse) return
        bind(GL.GL_TEXTURE0 + INVERSE_UNIT, GL.GL_TEXTURE_2D, inverse)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R16F, table.size, 1, 0, GL.GL_RED, GL.GL_HALF_FLOAT, halves(table.size) { table[it] })
        uploadedInverse = table
    }

    private fun uploadLtm(field: Ltm.Field?) {
        if (field == null || field === uploadedLtm) return
        val n = field.width * field.height * Ltm.Z_BINS
        val data = halves(2 * n) { if (it and 1 == 0) field.weight[it shr 1] else field.sum[it shr 1] }
        bind(GL.GL_TEXTURE0 + LTM_UNIT, GL.GL_TEXTURE_3D, ltmGrid)
        val key = (field.width.toLong() shl 32) or field.height.toLong()
        if (key != ltmKey) GL.glTexImage3D(GL.GL_TEXTURE_3D, 0, GL.GL_RG16F, field.width, field.height, Ltm.Z_BINS, 0,
            GL.GL_RG, GL.GL_HALF_FLOAT, data)
        else GL.glTexSubImage3D(GL.GL_TEXTURE_3D, 0, 0, 0, 0, field.width, field.height, Ltm.Z_BINS,
            GL.GL_RG, GL.GL_HALF_FLOAT, data)
        ltmKey = key
        val curve = floatArrayOf(field.highlight, field.shadow, field.maxLift, field.contrast)
        bind(GL.GL_TEXTURE0 + CURVE_UNIT, GL.GL_TEXTURE_2D, ltmCurve)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, 1, 1, 0, GL.GL_RGBA, GL.GL_HALF_FLOAT, halves(4) { curve[it] })
        uploadedLtm = field
    }

    private inline fun halves(n: Int, value: (Int) -> Float): ByteBuffer {
        val out = ByteBuffer.allocateDirect(n * 2).order(ByteOrder.nativeOrder())
        for (i in 0 until n) out.putShort(2 * i, VfToneLutGl.toHalf(value(i)))
        return out
    }

    private fun destroy() {
        wanted?.done?.countDown()
        runCatching {
            luts.close(); photo.close(); mesh?.close(); probe?.close()
            if (program != 0) GL.glDeleteProgram(program)
            GL.glDeleteTextures(3, intArrayOf(inverse, ltmGrid, ltmCurve), 0)
            texture.detachFromGLContext()
        }
        if (display == EGL14.EGL_NO_DISPLAY) return
        runCatching {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (windowSurface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, windowSurface)
            if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
            EGL14.eglReleaseThread()
            EGL14.eglTerminate(display) // counted per eglInitialize
        }
    }

    private companion object {
        const val PAIR_WAIT_MS = 250L
        const val CLOSE_DELAY_MS = 1000L
        const val MAX_WINDOW_MISSES = 90
        const val EV_EASE = 0.15f
        const val LUT_UNIT = 1
        const val INVERSE_UNIT = 2
        const val LTM_UNIT = 3
        const val CURVE_UNIT = 4
    }
}

internal object IspLookShader {
    val UNIFORMS = listOf("u_isp", "u_inverse", "u_ltm_ab", "u_ltm_curve", "u_matrix", "u_gain", "u_mode",
        "u_ltm_scale", "u_lowSize")

    fun fragment(): String = "#version 300 es\n" +
        "#extension GL_OES_EGL_image_external_essl3 : require\n" +
        "precision highp float;\nprecision highp int;\nprecision mediump samplerExternalOES;\n" +
        "#define VFHP highp\n#define VF_TEX texture\n" +
        VfToneLut.glsl + "\n" + GlesLtm.APPLY_GLSL + "\n" + PhotoLutGl.glsl + "\n" + """
uniform samplerExternalOES u_isp;
uniform highp sampler2D u_inverse;
uniform mat3 u_matrix;
uniform float u_gain;
uniform vec2 u_lowSize;
uniform int u_mode; // 0 RAW preview, 1 photo look, 2 photo look with LTM
in highp vec2 tex;
out vec4 fragColor;
float decode(float e) {
    const float n = ${TABLE}.0;
    return textureLod(u_inverse, vec2((e * (n - 1.0) + 0.5) / n, 0.5), 0.0).r;
}
float ign(vec2 p, float ch) {
    return fract(52.9829189 * fract(dot(p + ch * 19.19, vec2(0.06711056, 0.00583715))));
}
void main() {
    vec3 e = texture(u_isp, tex).rgb;
    vec3 scene = u_matrix * vec3(decode(e.r), decode(e.g), decode(e.b)) * u_gain;
    vec3 enc;
    if (u_mode == 0) {
        vec3 v = max(scene, vec3(0.0)) * ${VfGpuImport.RAW_VF_EV_GAIN};
        enc = pow(v / (vec3(1.0) + v), vec3(1.0 / 2.2));
    } else {
        if (u_mode == 2) scene *= exp2(ltm_gain(tex * u_lowSize + 0.5, scene));
        enc = vfToneLut(scene);
    }
    enc = photoCube(enc);
    vec2 p = gl_FragCoord.xy;
    enc += (vec3(ign(p, 0.0), ign(p, 1.0), ign(p, 2.0)) - 0.5) / 255.0;
    fragColor = vec4(enc, 1.0);
}
"""

    /** Same quads the RAW sampler reads: guide texel (x, y) * LOW_DF. */
    fun probe(): String = "#version 300 es\n" +
        "#extension GL_OES_EGL_image_external_essl3 : require\n" +
        "precision highp float;\nprecision mediump samplerExternalOES;\n" + """
uniform samplerExternalOES u_isp;
uniform vec2 u_guide;
out vec4 fragColor;
void main() {
    vec2 uv = (floor(gl_FragCoord.xy) * ${BguGeometry.LOW_DF}.0 + 0.5) / u_guide;
    fragColor = vec4(texture(u_isp, uv).rgb, 1.0);
}
"""

    const val TABLE = 256
}

/** The last ISP frames at the RAW sample points, with their timestamps. GL thread. */
private class IspProbe {
    private val program = BguGlSlice.link(BguSlice.vertexShader(), IspLookShader.probe())
    private val uIsp = GL.glGetUniformLocation(program, "u_isp")
    private val uGuide = GL.glGetUniformLocation(program, "u_guide")
    private val mesh = IspMesh(program)
    private val textures = IntArray(SLOTS).also { GL.glGenTextures(SLOTS, it, 0) }
    private val buffers = IntArray(SLOTS).also { GL.glGenFramebuffers(SLOTS, it, 0) }
    private val stamps = LongArray(SLOTS) { Long.MIN_VALUE }
    private var next = 0
    private var w = 0
    private var h = 0
    private var bytes: ByteBuffer? = null

    fun sample(camera: Int, timestamp: Long, guideW: Int, guideH: Int) {
        val low = BguGeometry.lowDims(guideW, guideH)
        if (low[0] != w || low[1] != h) resize(low[0], low[1])
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, buffers[next])
        GL.glInvalidateFramebuffer(GL.GL_FRAMEBUFFER, 1, intArrayOf(GL.GL_COLOR_ATTACHMENT0), 0)
        GL.glViewport(0, 0, w, h)
        GL.glUseProgram(program)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, camera)
        GL.glUniform1i(uIsp, 0)
        GL.glUniform2f(uGuide, guideW.toFloat(), guideH.toFloat())
        mesh.draw(0, false, null)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        stamps[next] = timestamp
        next = (next + 1) % SLOTS
    }

    private fun resize(width: Int, height: Int) {
        w = width; h = height
        stamps.fill(Long.MIN_VALUE)
        for (i in 0 until SLOTS) {
            GL.glBindTexture(GL.GL_TEXTURE_2D, textures[i])
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, null)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, buffers[i])
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, textures[i], 0)
        }
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        bytes = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
    }

    fun read(timestamp: Long, width: Int, height: Int): FloatArray? {
        if (width != w || height != h) return null
        val slot = stamps.indexOfFirst { it != Long.MIN_VALUE && abs(it - timestamp) < FrameExposures.SAME_FRAME_NS }
        if (slot < 0) return null
        val b = bytes ?: return null
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, buffers[slot])
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 4)
        b.position(0)
        GL.glReadPixels(0, 0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, b)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        val n = w * h
        return FloatArray(3 * n) { (b.get(4 * (it % n) + it / n).toInt() and 255) / 255f }
    }

    fun close() {
        GL.glDeleteTextures(SLOTS, textures, 0)
        GL.glDeleteFramebuffers(SLOTS, buffers, 0)
        GL.glDeleteProgram(program)
        mesh.close()
    }

    private companion object { const val SLOTS = 8 }
}

/** Full-window quad, or the lens profile mesh of [BguGlSlice]. GL thread. */
private class IspMesh(program: Int) {
    private val position = GL.glGetAttribLocation(program, "position")
    private val uv = GL.glGetAttribLocation(program, "uv")
    private val vbo = IntArray(2).also { GL.glGenBuffers(2, it, 0) }
    private var key: List<Any?>? = null
    private var mode = GL.GL_TRIANGLE_STRIP
    private var count = 4

    fun draw(rotation: Int, mirrored: Boolean, lens: ProfileLensDistortion.Rational?) {
        val wanted = listOf(rotation, mirrored, lens?.let { System.identityHashCode(it) })
        if (wanted != key) {
            key = wanted
            val corners = BguGeometry.displayUv(rotation, mirrored)
            val (p, t) = if (lens == null) {
                BguGlSlice.floatBufferOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f) to BguGlSlice.floatBufferOf(*corners)
            } else BguGlSlice.lensMesh(corners, lens)
            mode = if (lens == null) GL.GL_TRIANGLE_STRIP else GL.GL_TRIANGLES
            count = p.capacity() / 2
            for ((id, data) in listOf(vbo[0] to p, vbo[1] to t)) {
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, id)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, data.capacity() * 4, data, GL.GL_STATIC_DRAW)
            }
        }
        for ((id, at) in listOf(vbo[0] to position, vbo[1] to uv)) {
            if (at < 0) continue
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, id)
            GL.glEnableVertexAttribArray(at)
            GL.glVertexAttribPointer(at, 2, GL.GL_FLOAT, false, 0, 0)
        }
        GL.glDrawArrays(mode, 0, count)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
    }

    fun close() = GL.glDeleteBuffers(2, vbo, 0)
}
