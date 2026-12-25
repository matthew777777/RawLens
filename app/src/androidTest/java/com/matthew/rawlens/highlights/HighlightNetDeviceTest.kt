// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Bitmap
import android.opengl.EGL14.*
import android.opengl.GLES20.*
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sin
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

/** The highlight network on a phone: GPU shader against its CPU twin, and real overexposed photos against the opposed method. */
class HighlightNetDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    /** Bright coloured blobs over a gradient, cut off at the sensor's white level. */
    private fun scene(width: Int, height: Int, pattern: BayerPattern): ByteBuffer {
        val raw = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.nativeOrder())
        val shorts = raw.asShortBuffer()
        val gain = floatArrayOf(0.55f, 1f, 0.7f)
        for (y in 0 until height) for (x in 0 until width) {
            val u = x / width.toFloat(); val v = y / height.toFloat()
            fun blob(cx: Float, cy: Float, r: Float) = exp(-((u - cx) * (u - cx) + (v - cy) * (v - cy)) / (r * r))
            val c = pattern.colorOrdinalAt(x, y)
            val tint = when (c) { 0 -> 1f + u; 1 -> 1f; else -> 1.6f - u }
            val level = 0.08f + 0.35f * v + 1.6f * blob(0.3f, 0.4f, 0.2f) + 1.1f * blob(0.75f, 0.6f, 0.15f) + 0.05f * sin(x * 0.7f) * sin(y * 0.9f)
            shorts.put(y * width + x, (BLACK + level * tint * gain[c] * (WHITE - BLACK)).coerceIn(BLACK, WHITE).toInt().toShort())
        }
        return raw
    }

    @Test fun shaderMatchesTheCpuTwin() {
        assertTrue("network missing", HighlightNet.load(context))
        val w = 1024; val h = 768
        val white = floatArrayOf(0.55f, 1f, 0.7f); val balance = FloatArray(3) { 1f / white[it] }
        val processor = Gles31AmazeProcessor(context)
        try {
            for (pattern in BayerPattern.entries) {
                val raw = scene(w, h, pattern)
                val cells = IntArray(4) { pattern.colorOrdinalAt(it and 1, it shr 1) }
                val black = FloatArray(4) { BLACK }
                val guide = requireNotNull(HighlightNet.look(raw, 0L, w * 2, w, h, black, WHITE, cells, balance, 1f))
                assertTrue(guide.rgba.isNotEmpty() && guide.rgba.all(Float::isFinite))
                val shorts = raw.asShortBuffer()
                val cpu = FloatArray(w * h) { (shorts.get(it) - BLACK) / (WHITE - BLACK) }
                val before = cpu.copyOf()
                assertTrue(requireNotNull(HighlightNet.bayer(cpu, w, h, cells, balance, 1f, null)).changed)
                assertTrue("nothing rebuilt", cpu.indices.count { cpu[it] > before[it] } > w * h / 50)
                fun rgb(out: AmazeGpuOutput): FloatArray = processor.readbackHalfFloat(out).let { b -> FloatArray(w * h * 4) { VfGpuImport.halfBitsToFloat(b.getShort(it * 2)) } }
                val gpu = processor.processRaw(
                    GpuRawAmazeInput(raw, RawPlaneLayout(w, h, w * 2, 2), RawCrop(0, 0, w, h), RawNormalization(pattern, List(4) { BLACK }, WHITE), null,
                        opposedBalance = balance, highlightGuide = guide),
                    cameraWhiteNormalized = white, whiteWindow = SceneLinearColorProcessor.WHITE_WINDOW_OFF) { rgb(it) }
                val twin = processor.process(UnpackedRawCfa(w, h, pattern, cpu, RawCrop(0, 0, w, h)),
                    cameraWhiteNormalized = white, whiteWindow = SceneLinearColorProcessor.WHITE_WINDOW_OFF) { rgb(it) }
                var worst = 0f; var sum = 0.0; var n = 0
                for (i in gpu.indices) if (i % 4 != 3) { val e = abs(gpu[i] - twin[i]) / maxOf(0.1f, twin[i]); worst = maxOf(worst, e); sum += e; n++ }
                Log.i(TAG, "shader against CPU, $pattern: mean ${sum / n}, worst $worst, brightest ${twin.max()}")
                assertTrue("$pattern mean ${sum / n}", sum / n < 2e-4)
                assertTrue("$pattern worst $worst", worst < 0.02f)
            }
        } finally { processor.close() }
    }

    /** `<name>_<neutral R>_<neutral B>.raw16` (4080 x 3060, GBRG, black 64, white 1023) in the app's external files, folder highlight. */
    @Test fun realPhotosAgainstOpposed() {
        val dir = File(context.getExternalFilesDir(null), "highlight")
        val shots = dir.listFiles { f -> f.extension == "raw16" }?.sorted().orEmpty()
        assumeTrue("push the test photos first", shots.isNotEmpty())
        assertTrue(HighlightNet.load(context))
        val ready = HighlightNet::class.java.getDeclaredField("ready").apply { isAccessible = true }
        val coordinator = RawDevelopmentCoordinator(context)
        try {
            for (shot in shots) {
                val (r, b) = shot.nameWithoutExtension.split("_").takeLast(2).map(String::toDouble)
                val raw = ByteBuffer.allocateDirect(W * H * 2).order(ByteOrder.nativeOrder())
                shot.inputStream().channel.use { while (raw.hasRemaining()) check(it.read(raw) > 0) }
                raw.flip()
                val times = mapOf("opposed" to ArrayList<Long>(), "network" to ArrayList())
                val looks = ArrayList<Long>()
                repeat(5) { round ->
                    for (mode in if (round % 2 == 0) listOf("opposed", "network") else listOf("network", "opposed")) {
                        ready.set(HighlightNet, mode == "network")
                        val t = SystemClock.elapsedRealtime()
                        val done = coordinator.developJpeg(raw, metadata(r, b), settings = RawDevelopmentSettings(), outputSettings = JpegOutputSettings())
                        times.getValue(mode) += SystemClock.elapsedRealtime() - t
                        if (round == 4) File(dir, "${shot.nameWithoutExtension}_$mode.jpg").outputStream().use { done.bitmap.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                        done.bitmap.recycle()
                    }
                    val t = SystemClock.elapsedRealtime()
                    HighlightNet.look(raw, 0L, W * 2, W, H, FloatArray(4) { BLACK }, WHITE, intArrayOf(1, 2, 0, 1), floatArrayOf((1 / r).toFloat(), 1f, (1 / b).toFloat()), 1f)
                    looks += SystemClock.elapsedRealtime() - t
                }
                Log.i(TAG, "${shot.nameWithoutExtension}: develop ms opposed ${times["opposed"]}, network ${times["network"]}; network alone $looks")
            }
        } finally { ready.set(HighlightNet, true); coordinator.close() }
    }

    /** Saves every pushed photo with each tone mapper, old and new recovery, to compare by eye how much of a blown sky's edge stays visible. */
    @Test fun renderWithBothToneMappers() {
        val dir = File(context.getExternalFilesDir(null), "highlight")
        val shots = dir.listFiles { f -> f.extension == "raw16" }?.sorted().orEmpty()
        assumeTrue("push the test photos first", shots.isNotEmpty())
        assertTrue(HighlightNet.load(context))
        val ready = HighlightNet::class.java.getDeclaredField("ready").apply { isAccessible = true }
        val coordinator = RawDevelopmentCoordinator(context)
        try {
            for (shot in shots) {
                val (r, b) = shot.nameWithoutExtension.split("_").takeLast(2).map(String::toDouble)
                val raw = ByteBuffer.allocateDirect(W * H * 2).order(ByteOrder.nativeOrder())
                shot.inputStream().channel.use { while (raw.hasRemaining()) check(it.read(raw) > 0) }
                raw.flip()
                for (mapper in listOf(PhotoToneMapper.SIGMOID, PhotoToneMapper.AGX)) for (mode in listOf("opposed", "network")) {
                    ready.set(HighlightNet, mode == "network")
                    val done = coordinator.developJpeg(raw, metadata(r, b), settings = RawDevelopmentSettings(), outputSettings = JpegOutputSettings(toneMapper = mapper))
                    File(dir, "${shot.nameWithoutExtension.substringBefore('_')}-$mapper-$mode.jpg").outputStream().use { done.bitmap.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                    done.bitmap.recycle()
                }
            }
        } finally { ready.set(HighlightNet, true); coordinator.close() }
    }

    /** The viewfinder's cheap version: unclipped pixels must not move, a clipped channel must come back, and what a frame costs. */
    @Test fun viewfinderRule() {
        val display = eglGetDisplay(EGL_DEFAULT_DISPLAY)
        assertTrue(eglInitialize(display, IntArray(2), 0, IntArray(2), 0))
        val configs = arrayOfNulls<android.opengl.EGLConfig>(1)
        assertTrue(eglChooseConfig(display, intArrayOf(EGL_RENDERABLE_TYPE, 0x40, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
            EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE), 0, configs, 0, 1, IntArray(1), 0))
        val gl = eglCreateContext(display, configs[0], EGL_NO_CONTEXT, intArrayOf(EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE), 0)
        val surface = eglCreatePbufferSurface(display, configs[0], intArrayOf(EGL_WIDTH, 1080, EGL_HEIGHT, 1440, EGL_NONE), 0)
        assertTrue(eglMakeCurrent(display, surface, surface, gl))
        try {
            fun shader(type: Int, text: String) = glCreateShader(type).also { id ->
                glShaderSource(id, text); glCompileShader(id)
                val ok = IntArray(1); glGetShaderiv(id, GL_COMPILE_STATUS, ok, 0); assertTrue(glGetShaderInfoLog(id), ok[0] != 0)
            }
            shader(GL_FRAGMENT_SHADER, VfGpuImport.cpuFragmentShader(es3 = false))      // the old-phone version must compile too
            val p = glCreateProgram()
            glAttachShader(p, shader(GL_VERTEX_SHADER, VfGpuImport.gpuVertexShader())); glAttachShader(p, shader(GL_FRAGMENT_SHADER, VfGpuImport.cpuFragmentShader(es3 = true)))
            glLinkProgram(p); glUseProgram(p)
            val id = IntArray(1); glGenTextures(1, id, 0); glBindTexture(GL_TEXTURE_2D, id[0])
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            // Three columns: nothing clipped, green clipped on a neutral grey, all clipped.
            val texels = ByteBuffer.allocateDirect(4 * 16).order(ByteOrder.nativeOrder())
            for (v in floatArrayOf(.2f, .4f, .4f, .28f, .6f, 1f, 1f, .84f, 1f, 1f, 1f, 1f, .2f, .4f, .4f, .28f)) texels.putFloat(v)
            texels.flip()
            android.opengl.GLES30.glTexImage2D(GL_TEXTURE_2D, 0, android.opengl.GLES30.GL_RGBA32F, 4, 1, 0, GL_RGBA, GL_FLOAT, texels)
            fun at(n: String) = glGetUniformLocation(p, n)
            glUniform1i(at("raw"), 0); glUniform1i(at("u_ltm_ab"), 1); glUniform1i(at("u_photoCube"), 2); glUniform1i(at("u_applyLens"), 0); glUniform1i(at("u_jpeg"), 0)
            glUniform4f(at("gains"), 2f, 1f, 1f, 1f / .7f)
            glUniformMatrix3fv(at("color"), 1, false, floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f), 0)
            val quad = ByteBuffer.allocateDirect(48).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(floatArrayOf(-1f, -1f, 0f, 0f, 3f, -1f, 2f, 0f, -1f, 3f, 0f, 2f)) }
            for ((k, n) in listOf("position", "uv").withIndex()) { val a = glGetAttribLocation(p, n); glEnableVertexAttribArray(a); quad.position(k * 2); glVertexAttribPointer(a, 2, GL_FLOAT, false, 16, quad) }
            glViewport(0, 0, 1080, 1440)
            val px = ByteBuffer.allocateDirect(4)
            val seen = List(2) { on ->
                glUniform1f(at("u_hl"), on.toFloat()); glDrawArrays(GL_TRIANGLES, 0, 3)
                List(3) { c -> px.clear(); glReadPixels(135 + 270 * c, 700, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px); IntArray(3) { px.get(it).toInt() and 255 } }
            }
            assertTrue("GL error", glGetError() == GL_NO_ERROR)
            Log.i(TAG, "viewfinder off ${seen[0].map { it.toList() }} on ${seen[1].map { it.toList() }}")
            assertTrue((0..2).all { abs(seen[0][0][it] - seen[1][0][it]) <= 1 })
            assertTrue("clipped green came back neutral", seen[1][1].max() - seen[1][1].min() <= 3)
            assertTrue("and brighter than the fade", seen[1][1][1] > seen[0][1][1])
            assertTrue("blown white is neutral", seen[1][2].max() - seen[1][2].min() <= 2 && seen[1][2][1] > seen[1][1][1])
            val ms = List(2) { ArrayList<Double>() }
            repeat(12) { r -> for (on in if (r % 2 == 0) 0..1 else 1 downTo 0) {
                glUniform1f(at("u_hl"), on.toFloat()); glFinish()
                val t = System.nanoTime(); repeat(10) { glClear(GL_COLOR_BUFFER_BIT); glDrawArrays(GL_TRIANGLES, 0, 3); glFlush() }; glFinish()
                ms[on] += (System.nanoTime() - t) / 1e7
            } }
            Log.i(TAG, "viewfinder frame 1080x1440, ms: off %.3f, on %.3f".format(ms[0].sorted()[6], ms[1].sorted()[6]))
        } finally {
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT); eglDestroySurface(display, surface); eglDestroyContext(display, gl)
        }
    }

    private fun metadata(r: Double, b: Double): RawFrameMetadata {
        val full = IntRectSnapshot(0, 0, W, H)
        fun m(vararg v: Int) = ImmutableDoubleValues(DoubleArray(9) { v[it] / 65536.0 })
        return RawFrameMetadata(
            cameraId = "highlight-test", timestampNanos = 1L, frameNumber = 1L, imageWidth = W, imageHeight = H, imageCrop = full, rawPlaneCount = 1,
            rawPlaneRowStride = W * 2, rawPlanePixelStride = 2, exifOrientation = 1, sensorOrientationDegrees = 0, sensitivityIso = 50,
            exposureTimeNanos = 1_000_000L, frameDurationNanos = 33_333_333L, rollingShutterSkewNanos = null, cfaPattern = BayerPattern.GBRG,
            rawDevelopmentUnsupportedReason = null, blackLevels = ImmutableFloatValues(FloatArray(4) { BLACK }), blackLevelSource = BlackLevelSource.STATIC,
            whiteLevel = WHITE, whiteLevelSource = WhiteLevelSource.STATIC, pixelArraySize = W to H, activeArray = full, preCorrectionActiveArray = full,
            rawCropRegion = null, bufferGeometry = RawBufferGeometry.Supported(0, 0, RawCrop(0, 0, W, H), "highlight-test"),
            lensShadingAlreadyApplied = false, lensShadingMap = null, hotPixels = emptyList(), wbGains = null,
            neutralColorPoint = ImmutableDoubleValues(doubleArrayOf(r, 1.0, b)), colorCorrectionTransform = null, colorMatrix1 = null, colorMatrix2 = null,
            cameraCalibration1 = null, cameraCalibration2 = null, forwardMatrix1 = m(44115, 12782, 6293, 18100, 53622, -6187, 1419, -15234, 67896),
            forwardMatrix2 = null, referenceIlluminant1 = null, referenceIlluminant2 = null, noiseProfile = null, sensorPixelMode = null,
            rawBinningFactorUsed = false, activePhysicalCameraId = null)
    }

    private companion object {
        const val TAG = "HighlightNetTest"
        const val BLACK = 64f
        const val WHITE = 1023f
        const val W = 4080
        const val H = 3060
    }
}
