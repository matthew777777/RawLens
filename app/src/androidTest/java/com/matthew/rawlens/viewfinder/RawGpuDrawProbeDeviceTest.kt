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
 * Which draw from a storage buffer kills the driver (Pixel 10, PowerVR)? One variant per test: run with the
 * test orchestrator, so that a crash ends only its own process. Tag RawGpuDraw. Opt-in: -e rawlensDrawProbe true
 */
@RunWith(AndroidJUnit4::class)
class RawGpuDrawProbeDeviceTest {
    @Test fun a1SmallShaderPlainBuffer() = draw("small plain", small = true, camera = false)
    @Test fun a2SmallShaderCamera() = draw("small camera", small = true)
    @Test fun a3SmallShaderCameraFramebuffer() = draw("small camera fbo", small = true, fbo = true)
    @Test fun b1FullShaderPlainBuffer() = draw("full plain", camera = false)
    @Test fun b2FullShaderCamera() = draw("full camera")
    @Test fun b3FullShaderCameraFramebuffer() = draw("full camera fbo", fbo = true)
    @Test fun c1FullShaderSlotZero() = draw("full camera slot 0", slot = 0)
    @Test fun c2FullShaderVertexBuffer() = draw("full camera vbo", vbo = true)
    @Test fun c3FullShaderBindRange() = draw("full camera range", range = true)
    @Test fun c4FullShaderAllSlots() = draw("full camera all slots", fillSlots = true)
    @Test fun c5FullShaderNoTextures() = draw("full camera no textures", textures = false)
    @Test fun d1TextureShaderNoStorage() = draw("full texture shader", storage = false, camera = false)

    private fun draw(name: String, small: Boolean = false, camera: Boolean = true, fbo: Boolean = false, slot: Int = 5,
                     vbo: Boolean = false, range: Boolean = false, fillSlots: Boolean = false, textures: Boolean = true, storage: Boolean = true) {
        assumeTrue("Pass -e rawlensDrawProbe true", InstrumentationRegistry.getArguments().getString("rawlensDrawProbe") == "true")
        val body: (HardwareBuffer?, Long) -> Unit = { buffer, bytes ->
            startEgl()
            Log.i(TAG, "$name: gpu=${GL.glGetString(GL.GL_RENDERER)}")
            val fragment = (if (small) SMALL else VfGpuImport.gpuFragmentShader(fromBuffer = storage)).replace("binding = 5", "binding = $slot")
            val program = program(VfGpuImport.gpuVertexShader(es31 = storage), fragment)
            GL.glUseProgram(program)
            if (storage) {
                if (buffer != null) {
                    assertTrue("$name: import refused", VfEglImport.bindRawBuffer(buffer, bytes))
                    val id = IntArray(1)
                    GL.glGetIntegeri_v(GL.GL_SHADER_STORAGE_BUFFER_BINDING, 5, id, 0)
                    if (range) GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 5, id[0], 0, (bytes and 3L.inv()).toInt())
                    if (slot != 5) GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, slot, id[0])
                } else GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, slot, plain(1 shl 20))
                if (fillSlots) for (i in 0..7) if (i != slot) GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, i, plain(4096))
            }
            samplers(program, textures)
            // Every pixel reads the first quads: inside the buffer whatever its size.
            GL.glUniform2i(GL.glGetUniformLocation(program, "u_frameSize"), 64, 64)
            GL.glUniform1i(GL.glGetUniformLocation(program, "u_pitch"), 64)
            GL.glUniform4i(GL.glGetUniformLocation(program, "u_denQ"), 65472, 65472, 65472, 65472)
            GL.glUniform4i(GL.glGetUniformLocation(program, "u_chans"), 0, 1, 2, 3)
            if (fbo) {
                val t = IntArray(1).also { GL.glGenTextures(1, it, 0) }
                GL.glActiveTexture(GL.GL_TEXTURE0 + 15)
                GL.glBindTexture(GL.GL_TEXTURE_2D, t[0])
                GL.glTexStorage2D(GL.GL_TEXTURE_2D, 1, GL.GL_RGBA16F, 64, 64)
                val f = IntArray(1).also { GL.glGenFramebuffers(1, it, 0) }
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, f[0])
                GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, t[0], 0)
            }
            GL.glViewport(0, 0, 64, 64)
            val quad = ByteBuffer.allocateDirect(64).order(ByteOrder.nativeOrder()).asFloatBuffer()
            quad.put(floatArrayOf(-1f, -1f, 0f, 1f, 1f, -1f, 1f, 1f, -1f, 1f, 0f, 0f, 1f, 1f, 1f, 0f)).position(0)
            val position = GL.glGetAttribLocation(program, "position")
            val uv = GL.glGetAttribLocation(program, "uv")
            GL.glEnableVertexAttribArray(position); GL.glEnableVertexAttribArray(uv)
            if (vbo) {
                val b = IntArray(1).also { GL.glGenBuffers(1, it, 0) }
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, b[0])
                GL.glBufferData(GL.GL_ARRAY_BUFFER, 64, quad, GL.GL_STATIC_DRAW)
                GL.glVertexAttribPointer(position, 2, GL.GL_FLOAT, false, 16, 0)
                GL.glVertexAttribPointer(uv, 2, GL.GL_FLOAT, false, 16, 8)
            } else {
                GL.glVertexAttribPointer(position, 2, GL.GL_FLOAT, false, 16, quad)
                GL.glVertexAttribPointer(uv, 2, GL.GL_FLOAT, false, 16, quad.duplicate().position(2))
            }
            Log.i(TAG, "$name: drawing, error=${GL.glGetError()}")
            GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
            GL.glFinish()
            val error = GL.glGetError()
            Log.i(TAG, "$name: SURVIVED error=$error")
            VfEglImport.releaseRawBuffers()
            assertTrue("$name: GL $error", error == 0)
        }
        Log.i(TAG, "$name: start")
        if (camera) withFrame(body) else body(null, 0)
    }

    private fun plain(size: Int): Int {
        val b = IntArray(1).also { GL.glGenBuffers(1, it, 0) }
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, b[0])
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, size, ByteBuffer.allocateDirect(size), GL.GL_STATIC_DRAW)
        return b[0]
    }

    /** Every sampler on a unit of its own, with a small texture of its kind unless [bind] is off. */
    private fun samplers(program: Int, bind: Boolean) {
        val count = IntArray(1).also { GL.glGetProgramiv(program, GL.GL_ACTIVE_UNIFORMS, it, 0) }[0]
        var unit = 0
        for (i in 0 until count) {
            val size = IntArray(1); val type = IntArray(1)
            val name = GL.glGetActiveUniform(program, i, size, 0, type, 0)
            val target = when (type[0]) {
                GL.GL_SAMPLER_2D, GL.GL_UNSIGNED_INT_SAMPLER_2D -> GL.GL_TEXTURE_2D
                GL.GL_SAMPLER_3D -> GL.GL_TEXTURE_3D
                GL.GL_SAMPLER_2D_ARRAY -> GL.GL_TEXTURE_2D_ARRAY
                else -> continue
            }
            GL.glUniform1i(GL.glGetUniformLocation(program, name), unit)
            if (bind) {
                val t = IntArray(1).also { GL.glGenTextures(1, it, 0) }
                val format = if (type[0] == GL.GL_UNSIGNED_INT_SAMPLER_2D) GL.GL_R16UI else GL.GL_RGBA8
                GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
                GL.glBindTexture(target, t[0])
                if (target == GL.GL_TEXTURE_2D) GL.glTexStorage2D(target, 1, format, 8, 8) else GL.glTexStorage3D(target, 1, format, 8, 8, 8)
                GL.glTexParameteri(target, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
                GL.glTexParameteri(target, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            }
            unit++
        }
    }

    private fun program(vertex: String, fragment: String): Int {
        val id = GL.glCreateProgram()
        for ((type, source) in listOf(GL.GL_VERTEX_SHADER to vertex, GL.GL_FRAGMENT_SHADER to fragment)) {
            val s = GL.glCreateShader(type)
            GL.glShaderSource(s, source); GL.glCompileShader(s)
            val ok = IntArray(1).also { GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS, it, 0) }
            assertTrue(GL.glGetShaderInfoLog(s), ok[0] != 0)
            GL.glAttachShader(id, s)
        }
        GL.glLinkProgram(id)
        val ok = IntArray(1).also { GL.glGetProgramiv(id, GL.GL_LINK_STATUS, it, 0) }
        assertTrue(GL.glGetProgramInfoLog(id), ok[0] != 0)
        return id
    }

    private fun withFrame(work: (HardwareBuffer?, Long) -> Unit) {
        val inst = InstrumentationRegistry.getInstrumentation()
        val context = inst.targetContext
        inst.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        SystemClock.sleep(1000)
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = manager.cameraIdList.first {
            val c = manager.getCameraCharacteristics(it)
            c.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK &&
                c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.RAW_SENSOR)?.isNotEmpty() == true
        }
        val size = manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            .getOutputSizes(ImageFormat.RAW_SENSOR).filter { it.width.toLong() * it.height <= 17_000_000 }.maxBy { it.width.toLong() * it.height }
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
        val camera = opened.poll(10, TimeUnit.SECONDS) as? CameraDevice ?: throw AssertionError("camera did not open")
        val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.RAW_SENSOR, 3, SessionRecoveryPolicy.DATA_READER_USAGE)
        try {
            val images = ArrayBlockingQueue<Image>(1)
            reader.setOnImageAvailableListener({ r -> r.acquireNextImage()?.let { if (!images.offer(it)) it.close() } }, handler)
            val configured = ArrayBlockingQueue<Any>(1)
            @Suppress("DEPRECATION")
            camera.createCaptureSession(listOf(reader.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(session: CameraCaptureSession) { configured.offer(session) }
                override fun onConfigureFailed(session: CameraCaptureSession) { configured.offer("refused") }
            }, handler)
            val session = configured.poll(5, TimeUnit.SECONDS) as? CameraCaptureSession ?: throw AssertionError("session refused")
            session.setRepeatingRequest(camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(reader.surface) }.build(), null, handler)
            val image = images.poll(5, TimeUnit.SECONDS) ?: throw AssertionError("no frame")
            image.use { it.hardwareBuffer!!.use { b -> work(b, it.planes[0].rowStride.toLong() * size.height) } }
        } finally {
            camera.close()
            reader.close()
            thread.quitSafely()
        }
    }

    private fun startEgl() {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        EGL14.eglInitialize(display, IntArray(2), 0, IntArray(2), 0)
        val configs = arrayOfNulls<android.opengl.EGLConfig>(1)
        EGL14.eglChooseConfig(display, intArrayOf(EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE), 0, configs, 0, 1, IntArray(1), 0)
        val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, 0x30FB, 1, EGL14.EGL_NONE), 0)
        val surface = EGL14.eglCreatePbufferSurface(display, configs[0], intArrayOf(EGL14.EGL_WIDTH, 64, EGL14.EGL_HEIGHT, 64, EGL14.EGL_NONE), 0)
        assertTrue("no ES 3.1", EGL14.eglMakeCurrent(display, surface, surface, context))
    }

    private companion object {
        const val TAG = "RawGpuDraw"
        const val SMALL = "#version 310 es\nprecision highp float; precision highp int; in highp vec2 tex; out vec4 fragColor;" +
            "layout(std430, binding = 5) readonly buffer RawRows { highp uvec2 rows[]; };" +
            "void main() { highp uvec2 d = rows[int(tex.x * 63.0)]; fragColor = vec4(vec2(d & 255u) / 255.0, tex); }"
    }
}
