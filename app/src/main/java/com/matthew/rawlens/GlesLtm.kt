// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.opengl.GLES30
import android.opengl.GLES31
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * GPU side of [Ltm] on one GLES 3.1 context: the saved photo's output tail and the RAW
 * viewfinder each own one. Every pass works on the small grid (long edge <= [Ltm.GRID]) except
 * the reduce, which reads 16 taps per cell, so the whole solve costs about a millisecond at any
 * frame size and needs no readback: the apply step ([APPLY_GLSL]) samples the 3D bilateral grid
 * texture (weight, sum per light bin) and fetches the curve texture written by the last pass.
 *
 * Use: [reduce] (photo) or a host reduce program from [reduceSource] + [dispatchReduce] (viewfinder),
 * then [solve], then [bindApply] on the program that applies the gain.
 */
internal class GlesLtm(private val shaderBody: String) : Closeable {
    private val programs = HashMap<String, Int>()
    private var cells = 0
    private var tmp = 0
    private var hist = 0
    private var curve = 0
    private var windowBuffer = 0
    private var windowOf: Ltm.Window? = null
    private var ab = 0
    private var curveTexture = 0
    /** Bench only: GPU time of each solve pass in [passMs] (blur x, light, y, curve), from timer queries. */
    var timing = false
    val passMs = DoubleArray(4)
    var gridWidth = 0; private set
    var gridHeight = 0; private set
    var cell = 0; private set
    private var box = 1
    private var frameWidth = 0
    private var frameHeight = 0

    /** Allocates for a [width] x [height] frame; cheap when the grid is unchanged. */
    fun prepare(width: Int, height: Int) {
        frameWidth = width
        frameHeight = height
        val s = Ltm.cellSize(width, height)
        box = Ltm.boxSize(width, height)
        val gw = width / s
        val gh = height / s
        check(gw > 0 && gh > 0) { "LTM frame $width x $height is too small" }
        if (gw == gridWidth && gh == gridHeight && s == cell && ab != 0) return
        releaseGrid()
        cell = s; gridWidth = gw; gridHeight = gh
        val n = gw * gh
        cells = buffer(n * 16)
        tmp = buffer(n * Ltm.Z_BINS * 2 * 8)   // splats and the separable blur, two regions
        hist = buffer(HIST_BYTES)
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, HIST_BYTES, ZEROS.also { it.position(0) })
        curve = buffer(32)
        ab = texture3d(gw, gh, Ltm.Z_BINS)
        curveTexture = texture(GLES30.GL_RGBA32F, 2, 1, GLES30.GL_NEAREST)
        check("LTM allocation")
    }

    /** Photo: reduce the scene-linear RGBA16F [sceneTexture] (as prepared). */
    fun reduce(sceneTexture: Int) {
        val p = program("reduce", pass(0))
        GLES31.glUseProgram(p)
        GLES31.glBindImageTexture(0, sceneTexture, 0, false, 0, GLES31.GL_READ_ONLY, GLES30.GL_RGBA16F)
        GLES31.glUniform2i(GLES31.glGetUniformLocation(p, "u_ltm_size"), frameWidth, frameHeight)
        dispatchReduce(p)
    }

    /**
     * Viewfinder: a reduce program whose source comes from [hostHeader], which declares
     * `uniform highp ivec2 u_ltm_size;` and defines `highp vec3 ltm_scene(highp ivec2 p)`.
     */
    fun reduceProgram(key: String, hostHeader: String): Int =
        program("reduce:$key", "#version 310 es\n#define LTM_PASS 0\n#define LTM_SOURCE_CUSTOM\n" +
            "precision highp float;\nprecision highp int;\n" + hostHeader + "\n" + shaderBody)

    /** Runs a bound reduce [program]: the caller has set its source and u_ltm_size. */
    fun dispatchReduce(program: Int) {
        // The histograms and the light range are empty here: zeroed at allocation, then by each curve pass.
        GLES31.glUseProgram(program)
        grid(program)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, cells)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, tmp)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, hist)
        GLES31.glDispatchCompute(gridWidth, gridHeight, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
    }

    /**
     * Grid passes. [night], [noise], [blend] as in [Ltm.solve]; the curve stays on the GPU.
     * Exactly once per reduce: the reduce adds to the histograms, this pass reads and empties them.
     * [blend] < 1 eases from this instance's previous curve (the first call always takes the new one).
     */
    fun solve(window: Ltm.Window, settings: LtmSettings, night: Float, noise: Float = -1f, blend: Float = 1f) {
        uploadWindow(window)
        for (i in 0..4) GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, i,
            intArrayOf(cells, tmp, hist, curve, windowBuffer)[i])
        val sigma = settings.radius.coerceIn(0.005f, 0.2f) * maxOf(gridWidth, gridHeight) / 2f
        val radius = kotlin.math.ceil(3 * sigma).toInt()
        fun blur(p: Int) {
            GLES31.glUseProgram(p)
            grid(p)
            GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "u_radius"), radius)
            GLES31.glUniform1f(GLES31.glGetUniformLocation(p, "u_sigma"), sigma)
            GLES31.glDispatchCompute((gridWidth + 63) / 64, gridHeight, Ltm.Z_BINS)
            GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        }
        val timed = timing && GLES30.glGetString(GLES30.GL_EXTENSIONS).orEmpty().contains("GL_EXT_disjoint_timer_query")
        if (timing && !timed) passMs.fill(Double.NaN)
        val queries = IntArray(4)
        if (timed) GLES30.glGenQueries(4, queries, 0)
        fun begin(i: Int) { if (timed) GLES30.glBeginQuery(TIME_ELAPSED, queries[i]) }
        fun end() { if (timed) GLES30.glEndQuery(TIME_ELAPSED) }
        begin(0); blur(program("blurx", pass(1))); end()
        begin(1)
        blur(program("blurz", pass(4))); end()
        begin(2)
        GLES31.glBindImageTexture(0, ab, 0, true, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA16F)
        blur(program("blury", pass(2))); end()
        begin(3)
        val c = program("curve", pass(3))
        GLES31.glUseProgram(c)
        grid(c)
        GLES31.glUniform1f(GLES31.glGetUniformLocation(c, "u_amount_h"), Ltm.highlightAmount(settings))
        GLES31.glUniform1f(GLES31.glGetUniformLocation(c, "u_amount_s"), Ltm.shadowAmount(settings, night))
        GLES31.glUniform1f(GLES31.glGetUniformLocation(c, "u_contrast"),
            settings.localContrast.coerceIn(0f, 1f) + settings.detail.coerceIn(0f, 1f) - 1f)
        GLES31.glUniform1f(GLES31.glGetUniformLocation(c, "u_noise"), if (noise.isFinite()) noise else -1f)
        GLES31.glUniform1f(GLES31.glGetUniformLocation(c, "u_blend"), blend)
        GLES31.glBindImageTexture(1, curveTexture, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES30.GL_RGBA32F)
        GLES31.glDispatchCompute(1, 1, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT or GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or
            GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        end()
        if (timed) {
            GLES31.glFinish()
            val ns = IntArray(1)
            for (i in 0..3) {
                GLES30.glGetQueryObjectuiv(queries[i], GLES30.GL_QUERY_RESULT, ns, 0)
                passMs[i] = (ns[0].toLong() and 0xffffffffL) / 1e6
            }
            GLES30.glDeleteQueries(4, queries, 0)
        }
        check("LTM solve")
    }

    /** Points [program]'s u_ltm_* at the field, on texture units [abUnit] (3D) and [curveUnit]; frame px -> grid uv. */
    fun bindApply(program: Int, abUnit: Int, curveUnit: Int) {
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + abUnit)
        GLES31.glBindTexture(GLES30.GL_TEXTURE_3D, ab)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + curveUnit)
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, curveTexture)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(program, "u_ltm_ab"), abUnit)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(program, "u_ltm_curve"), curveUnit)
        GLES31.glUniform2f(GLES31.glGetUniformLocation(program, "u_ltm_scale"),
            1f / (cell * gridWidth), 1f / (cell * gridHeight))
    }

    /**
     * Photo tail: reduce and solve for the scene-linear [sceneTexture] when [settings] asks for LTM,
     * the curve for its mapper at Auto strength. False: nothing to apply.
     */
    fun photo(sceneTexture: Int, width: Int, height: Int, settings: JpegOutputSettings): Boolean {
        if (!settings.localToneMapping) return false
        prepare(width, height)
        reduce(sceneTexture)
        solve(Ltm.window(settings.toneMapper), photoSettings(settings), settings.ltmNight)
        return true
    }

    /** Tests and logs: the curve (ch, cs, cap, contrast, lo, hi, noise, valid). Stalls the GPU. */
    fun readCurve(): FloatArray {
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, curve)
        val mapped = GLES31.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, 32, GLES31.GL_MAP_READ_BIT) as ByteBuffer
        val out = FloatArray(8)
        mapped.order(ByteOrder.nativeOrder()).asFloatBuffer().get(out)
        GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        return out
    }

    /** Tests: the reduced grid (mean, 0, noise, 0 per cell). Stalls the GPU. */
    fun readCells(): FloatArray {
        val n = gridWidth * gridHeight * 4
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, cells)
        val mapped = GLES31.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, n * 4, GLES31.GL_MAP_READ_BIT) as ByteBuffer
        val out = FloatArray(n)
        mapped.order(ByteOrder.nativeOrder()).asFloatBuffer().get(out)
        GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        return out
    }

    override fun close() {
        programs.values.forEach { GLES31.glDeleteProgram(it) }
        programs.clear()
        releaseGrid()
        if (windowBuffer != 0) GLES31.glDeleteBuffers(1, intArrayOf(windowBuffer), 0)
        windowBuffer = 0
        windowOf = null
    }

    private fun releaseGrid() {
        val buffers = intArrayOf(cells, tmp, hist, curve).filter { it != 0 }.toIntArray()
        if (buffers.isNotEmpty()) GLES31.glDeleteBuffers(buffers.size, buffers, 0)
        val textures = intArrayOf(ab, curveTexture).filter { it != 0 }.toIntArray()
        if (textures.isNotEmpty()) GLES31.glDeleteTextures(textures.size, textures, 0)
        cells = 0; tmp = 0; hist = 0; curve = 0; ab = 0; curveTexture = 0
        gridWidth = 0; gridHeight = 0; cell = 0
    }

    private fun grid(p: Int) {
        GLES31.glUniform2i(GLES31.glGetUniformLocation(p, "u_grid"), gridWidth, gridHeight)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "u_cell"), cell)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "u_box"), box)
    }

    private fun uploadWindow(window: Ltm.Window) {
        if (windowOf === window && windowBuffer != 0) return
        val bytes = ByteBuffer.allocateDirect((4 + window.slope.size) * 4).order(ByteOrder.nativeOrder())
        bytes.asFloatBuffer().put(floatArrayOf(window.low, window.high, 0f, 0f)).put(window.slope)
        if (windowBuffer == 0) windowBuffer = buffer(0)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, windowBuffer)
        GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes.capacity(), bytes, GLES31.GL_STATIC_DRAW)
        windowOf = window
    }

    private fun pass(n: Int) = "#version 310 es\n#define LTM_PASS $n\n$shaderBody"

    private fun program(key: String, source: String): Int = programs.getOrPut(key) {
        val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        GLES31.glShaderSource(shader, source)
        GLES31.glCompileShader(shader)
        val ok = IntArray(1)
        GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(shader)
            GLES31.glDeleteShader(shader)
            error("LTM $key compile failed: $log")
        }
        val p = GLES31.glCreateProgram()
        GLES31.glAttachShader(p, shader)
        GLES31.glLinkProgram(p)
        GLES31.glDeleteShader(shader)
        GLES31.glGetProgramiv(p, GLES31.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(p)
            GLES31.glDeleteProgram(p)
            error("LTM $key link failed: $log")
        }
        p
    }

    private fun buffer(bytes: Int): Int {
        val id = IntArray(1).also { GLES31.glGenBuffers(1, it, 0) }[0]
        if (bytes > 0) {
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes, null, GLES31.GL_DYNAMIC_COPY)
        }
        return id
    }

    private fun texture(format: Int, w: Int, h: Int, filter: Int): Int {
        val id = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
        // A spare unit: the host's own bindings (VF raw frame, tone LUT) stay as they are.
        val active = IntArray(1).also { GLES31.glGetIntegerv(GLES31.GL_ACTIVE_TEXTURE, it, 0) }[0]
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + SCRATCH_UNIT)
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
        GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, format, w, h)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, filter)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, filter)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, 0)
        GLES31.glActiveTexture(active)
        return id
    }

    /** The bilateral grid: RGBA16F (weight, sum, 0, 1), linear in x, y and light, edges clamped. */
    private fun texture3d(w: Int, h: Int, d: Int): Int {
        val id = IntArray(1).also { GLES31.glGenTextures(1, it, 0) }[0]
        val active = IntArray(1).also { GLES31.glGetIntegerv(GLES31.GL_ACTIVE_TEXTURE, it, 0) }[0]
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + SCRATCH_UNIT)
        GLES31.glBindTexture(GLES30.GL_TEXTURE_3D, id)
        GLES30.glTexStorage3D(GLES30.GL_TEXTURE_3D, 1, GLES30.GL_RGBA16F, w, h, d)
        GLES31.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_LINEAR)
        GLES31.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_LINEAR)
        GLES31.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES30.GL_TEXTURE_3D, GLES30.GL_TEXTURE_WRAP_R, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES31.glActiveTexture(active)
        return id
    }

    private fun check(what: String) {
        val e = GLES31.glGetError()
        check(e == GLES31.GL_NO_ERROR) { "$what failed: GLES 0x${e.toString(16)}" }
    }

    companion object {
        const val ASSET = "shaders/ltm/ltm.glsl"
        /** GL_TIME_ELAPSED_EXT (EXT_disjoint_timer_query): bench timing only. */
        private const val TIME_ELAPSED = 0x88BF
        private const val HIST_BYTES = (Ltm.CELL_BINS * Ltm.NOISE_BINS + Ltm.BASE_BINS + 2) * 4
        private val ZEROS: ByteBuffer = ByteBuffer.allocateDirect(HIST_BYTES).order(ByteOrder.nativeOrder())

        /** GLSL ES 3.00+ apply step (fragment or compute). [pixel] is the frame px centre. */
        val APPLY_GLSL = """
uniform highp sampler3D u_ltm_ab;
uniform highp sampler2D u_ltm_curve;
uniform highp vec2 u_ltm_scale;
highp float ltm_gain(highp vec2 pixel, highp vec3 scene) {
    highp float y = dot(scene, vec3(${Ltm.YR}, ${Ltm.YG}, ${Ltm.YB}));
    highp float l = (y > 0.0 ? log2(y + ${Ltm.FLOOR}) : -14.0) - (${Ltm.GREY_LOG2});
    // Bilateral grid slice: bin k centre at light Z_LO + k, so z = l - Z_LO is the texel index.
    highp float z = clamp(l - (${Ltm.Z_LO}), 0.0, ${Ltm.Z_BINS - 1}.0);
    highp vec2 k = textureLod(u_ltm_ab, vec3(pixel * u_ltm_scale, (z + 0.5) / ${Ltm.Z_BINS}.0), 0.0).rg;
    highp vec4 c = texelFetch(u_ltm_curve, ivec2(0, 0), 0);
    highp float x = (k.y + ${Ltm.SUPPORT_EPS} * l) / (k.x + ${Ltm.SUPPORT_EPS});
    highp float g = x >= 0.0 ? x / (1.0 + c.x * x) - x : min(x / (1.0 - c.y * x) - x, c.z);
    return g + c.w * clamp(l - x, -1.0, 1.0);
}
""".trimIndent()

        const val AB_UNIT = 9
        const val CURVE_UNIT = 10
        /** Texture setup only; nothing stays bound here. */
        const val SCRATCH_UNIT = 11

        /** The mapper's own Highlights, Shadows and Clarity ([ToneZones.ltm]); all 0 = Auto. */
        fun photoSettings(settings: JpegOutputSettings) =
            settings.toneLook.zones[settings.toneMapper].ltm(settings.toneMapper)

        fun load(assets: android.content.res.AssetManager): String =
            assets.open(ASSET).bufferedReader().use { it.readText() }
    }
}
