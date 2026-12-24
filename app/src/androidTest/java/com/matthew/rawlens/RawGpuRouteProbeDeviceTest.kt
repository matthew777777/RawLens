// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.Image
import android.media.ImageReader
import android.opengl.EGL14
import android.opengl.EGLExt
import android.opengl.GLES31 as GL
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Which way can GLES read this phone's live camera RAW without a copy? Every reader usage x RAW16 / RAW10 x
 * (storage buffer, EGLImage texture); sampled words are compared with the CPU's view of the same frame.
 * Reports only, tag RawGpuRoute. Opt-in: -e rawlensRouteProbe true
 */
@RunWith(AndroidJUnit4::class)
class RawGpuRouteProbeDeviceTest {
    private val samples = 4096

    @Test fun reportRoutes() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensRouteProbe true to drive the camera", args.getString("rawlensRouteProbe") == "true")
        val inst = InstrumentationRegistry.getInstrumentation()
        val context = inst.targetContext
        inst.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        SystemClock.sleep(1000)
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = manager.cameraIdList.firstOrNull {
            val c = manager.getCameraCharacteristics(it)
            c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK &&
                c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.RAW_SENSOR)?.isNotEmpty() == true
        }
        assumeTrue("no RAW camera", id != null)
        val map = manager.getCameraCharacteristics(id!!).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val thread = HandlerThread("probe").apply { start() }
        val handler = Handler(thread.looper)
        val opened = ArrayBlockingQueue<Any>(1)
        try {
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) { opened.offer(camera) }
                override fun onDisconnected(camera: CameraDevice) { opened.offer("disconnected"); camera.close() }
                override fun onError(camera: CameraDevice, error: Int) { opened.offer("error $error"); camera.close() }
            }, handler)
        } catch (e: SecurityException) { throw AssertionError("camera permission", e) }
        val camera = opened.poll(10, TimeUnit.SECONDS) as? CameraDevice
        assertTrue("camera did not open", camera != null)
        val egl = startEgl()
        Log.i(TAG, "PHONE ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} api=${android.os.Build.VERSION.SDK_INT} " +
            "gpu=${GL.glGetString(GL.GL_RENDERER)} ${GL.glGetString(GL.GL_VERSION)} " +
            "external_buffer=${"GL_EXT_external_buffer" in GL.glGetString(GL.GL_EXTENSIONS)}")
        val cpu = HardwareBuffer.USAGE_CPU_READ_OFTEN
        val tex = HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE
        val data = HardwareBuffer.USAGE_GPU_DATA_BUFFER
        var good = 0
        try {
            for (format in listOf(ImageFormat.RAW_SENSOR, ImageFormat.RAW10)) {
                val size = map.getOutputSizes(format)?.filter { it.width.toLong() * it.height <= 17_000_000 }?.maxByOrNull { it.width.toLong() * it.height }
                val name = if (format == ImageFormat.RAW10) "RAW10" else "RAW16"
                if (size == null) { Log.i(TAG, "$name not offered"); continue }
                for ((label, usage) in listOf("cpu" to cpu, "cpu+tex" to (cpu or tex), "cpu+data" to (cpu or data),
                    "cpu+tex+data" to (cpu or tex or data), "data" to data)) {
                    val line = runCatching { probe(camera!!, handler, format, size.width, size.height, usage) }
                        .getOrElse { "FAILED ${it.javaClass.simpleName}: ${it.message?.take(120)}" }
                    if ("buffer=EXACT" in line || "texture=EXACT" in line) good++
                    Log.i(TAG, "$name ${size.width}x${size.height} $label: $line")
                }
            }
        } finally {
            VfEglImport.releaseRawBuffers()
            camera!!.close()
            EGL14.eglMakeCurrent(egl, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            thread.quitSafely()
        }
        Log.i(TAG, "DONE exact routes=$good")
    }

    private fun probe(camera: CameraDevice, handler: Handler, format: Int, w: Int, h: Int, usage: Long): String {
        val images = ArrayBlockingQueue<Image>(4)
        val reader = ImageReader.newInstance(w, h, format, 4, usage)
        reader.setOnImageAvailableListener({ r ->
            runCatching { r.acquireNextImage() }.getOrNull()?.let { if (!images.offer(it)) it.close() }
        }, handler)
        val configured = ArrayBlockingQueue<Any>(1)
        @Suppress("DEPRECATION")
        camera.createCaptureSession(listOf(reader.surface), object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) { configured.offer(session) }
            override fun onConfigureFailed(session: CameraCaptureSession) { configured.offer("refused") }
        }, handler)
        val session = configured.poll(5, TimeUnit.SECONDS) as? CameraCaptureSession
        try {
            if (session == null) return "session refused"
            val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(reader.surface) }
            session.setRepeatingRequest(request.build(), null, handler)
            var image: Image? = null
            // The third frame: past the first, still settling ones.
            for (i in 0..2) { image?.close(); image = images.poll(4, TimeUnit.SECONDS) ?: return "no frames ($i arrived)" }
            image!!.use { return check(it, format, w, h) }
        } finally {
            runCatching { session?.stopRepeating(); session?.close() }
            SystemClock.sleep(250)
            VfEglImport.releaseRawBuffers()
            while (true) (images.poll() ?: break).close()
            reader.close()
        }
    }

    private fun check(image: Image, format: Int, w: Int, h: Int): String {
        val buffer = image.hardwareBuffer ?: return "no hardware buffer"
        buffer.use {
            val plane = runCatching { image.planes[0] }.getOrNull()
            val bytes = plane?.buffer?.order(ByteOrder.nativeOrder())
            val stride = plane?.rowStride ?: if (format == ImageFormat.RAW10) w * 5 / 4 else w * 2
            val words = (stride.toLong() * h / 4).toInt()
            val gap = words / samples or 1
            val truth = bytes?.let { b -> IntArray(samples) { i -> val at = (i * gap).coerceAtMost(words - 1) * 4; if (at + 4 <= b.capacity()) b.getInt(at) else 0 } }
            fun verdict(got: IntArray?, want: IntArray?): String = when {
                got == null -> "refused"
                want == null -> "read, no CPU view, distinct=${got.toSet().size}"
                got.contentEquals(want) -> "EXACT"
                else -> "WRONG ${got.indices.count { got[it] != want[it] }}/$samples"
            }
            while (GL.glGetError() != 0) Unit
            // ANGLE crashes in the dispatch.
            val angle = GL.glGetString(GL.GL_RENDERER).contains("ANGLE")
            val viaBuffer = if (!angle && VfEglImport.bindRawBuffer(buffer, stride.toLong() * h)) run(BUFFER_CS, words, gap, w, 0) else null
            var viaTexture: IntArray? = null
            if (format == ImageFormat.RAW_SENSOR && VfGpuImport.rawTextureSafe(GL.glGetString(GL.GL_RENDERER))) {
                val egl = runCatching { VfEglImport.createEGLImage(buffer) }.getOrDefault(0L)
                if (egl != 0L) {
                    val t = IntArray(1).also { GL.glGenTextures(1, it, 0) }
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, t[0])
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
                    if (VfEglImport.bindEGLImageToTexture2D(egl, t[0]) == 0) viaTexture = run(TEXTURE_CS, w * h, (w * h) / samples or 1, w, t[0])
                    GL.glDeleteTextures(1, t, 0)
                    VfEglImport.destroyEGLImage(egl)
                }
            }
            val pixelGap = (w * h) / samples or 1
            val texTruth = bytes?.takeIf { format == ImageFormat.RAW_SENSOR }?.let { b -> IntArray(samples) { i ->
                val p = (i * pixelGap).coerceAtMost(w * h - 1); b.getShort(p / w * stride + p % w * 2).toInt() and 0xffff } }
            return "vulkan=${vulkan(buffer, format, w, h, stride)} stride=$stride buffer=${verdict(viaBuffer, truth)} texture=${if (format == ImageFormat.RAW_SENSOR) verdict(viaTexture, texTruth) else "-"}"
        }
    }

    /** The two-pass viewfinder's import and dispatch of this very buffer: "ok", or what refused. */
    private fun vulkan(buffer: HardwareBuffer, format: Int, w: Int, h: Int, stride: Int): String {
        if (!VfVulkan.available) return "none"
        val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        fun spv(name: String) = assets.open("shaders/vf/$name").use { it.readBytes() }
        val export = HardwareBuffer.create(w / 4 and 1.inv(), h / 4 and 1.inv(), HardwareBuffer.RGBA_FP16, 1,
            HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_GPU_COLOR_OUTPUT)
        try {
            var code = VfVulkan.initNative(spv("vf_superpixel_linear.spv"))
            if (code == VfVulkan.OK) code = VfVulkan.ensureOutputNative(export)
            if (code != VfVulkan.OK) return "setup ${VfVulkan.describe(code)}"
            val levels = FloatArray(4) { 64f }
            val (ip, fp) = VfVulkan.packParams(intArrayOf(0, 1, 2, 3), 0, 0, export.width, export.height, 4,
                if (format == ImageFormat.RAW10) stride else stride / 2, levels, 1023f)
            code = if (format == ImageFormat.RAW10) {
                VfVulkan.initRaw10Native(spv("vf_superpixel_raw10.spv"))
                VfVulkan.computeRaw10Native(buffer, ip, fp)
            } else {
                val (black, den) = VfLevels.toFixedQ6(levels, 1023f)
                val (max, lut) = VfLevels.lutFor(black, den)
                VfVulkan.uploadLutNative(max, lut)
                VfVulkan.computeNative(buffer, ip, fp)
            }
            return if (code == VfVulkan.OK) "ok" else VfVulkan.describe(code)
        } finally {
            VfVulkan.resetNative()
            export.close()
        }
    }

    private fun run(source: String, count: Int, gap: Int, width: Int, texture: Int): IntArray? {
        val shader = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
        GL.glShaderSource(shader, source); GL.glCompileShader(shader)
        val program = GL.glCreateProgram()
        GL.glAttachShader(program, shader); GL.glLinkProgram(program); GL.glDeleteShader(shader)
        val out = IntArray(1).also { GL.glGenBuffers(1, it, 0) }
        try {
            GL.glUseProgram(program)
            GL.glUniform3i(GL.glGetUniformLocation(program, "u"), count, gap, width)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, out[0])
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, samples * 4, null, GL.GL_DYNAMIC_READ)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, out[0])
            if (texture != 0) GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
            GL.glDispatchCompute(samples / 64, 1, 1)
            GL.glMemoryBarrier(GL.GL_BUFFER_UPDATE_BARRIER_BIT)
            GL.glFinish()
            if (GL.glGetError() != 0) return null
            val mapped = GL.glMapBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, samples * 4, GL.GL_MAP_READ_BIT) as? ByteBuffer ?: return null
            val got = IntArray(samples)
            mapped.order(ByteOrder.nativeOrder()).asIntBuffer().get(got)
            GL.glUnmapBuffer(GL.GL_SHADER_STORAGE_BUFFER)
            return got
        } finally {
            GL.glDeleteBuffers(1, out, 0)
            GL.glDeleteProgram(program)
        }
    }

    private fun startEgl(): android.opengl.EGLDisplay {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 0)
        val configs = arrayOfNulls<android.opengl.EGLConfig>(1)
        EGL14.eglChooseConfig(display, intArrayOf(EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE), 0, configs, 0, 1, IntArray(1), 0)
        val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, 0x30FB, 1, EGL14.EGL_NONE), 0)
        val surface = EGL14.eglCreatePbufferSurface(display, configs[0], intArrayOf(EGL14.EGL_WIDTH, 8, EGL14.EGL_HEIGHT, 8, EGL14.EGL_NONE), 0)
        assertTrue("no ES 3.1", EGL14.eglMakeCurrent(display, surface, surface, context))
        return display
    }

    private companion object {
        const val TAG = "RawGpuRoute"
        const val HEAD = "#version 310 es\nprecision highp float; precision highp int; layout(local_size_x = 64) in; uniform ivec3 u;" +
            "layout(std430, binding = 1) writeonly buffer Out { uint o[]; };"
        const val BUFFER_CS = HEAD + "layout(std430, binding = 5) readonly buffer In { uint w[]; };" +
            "void main() { int i = int(gl_GlobalInvocationID.x); o[i] = w[min(i * u.y, u.x - 1)]; }"
        const val TEXTURE_CS = HEAD + "layout(binding = 0) uniform highp usampler2D t;" +
            "void main() { int i = int(gl_GlobalInvocationID.x); int p = min(i * u.y, u.x - 1); o[i] = texelFetch(t, ivec2(p % u.z, p / u.z), 0).r; }"
    }
}
