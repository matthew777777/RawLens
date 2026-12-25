// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.display.DisplayManager
import android.media.MediaCodecList
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.GLES20
import android.os.Build
import java.io.File

/** Everything about the phone that needs no open Camera2 session. Each test returns the text of its own log file. */
internal object SystemTests {
    fun all(context: Context, cameras: List<CameraApiScan.Camera>): Map<String, () -> String> = linkedMapOf(
        "hardware" to { hardware(context) },
        "gpu" to ::gpu,
        "codecs" to ::codecs,
        "camera-apps" to { cameraApps(context) },
        "camera-files" to ::readableFiles,
        "camera-service" to { service(context, cameras) },
        "extensions" to { limited(EXTENSIONS_S) { extensions(context, cameras) } },
        "camera1" to ::camera1,
        "camera-classes" to ::cameraClasses,
    )

    private fun hardware(context: Context) = buildString {
        for (n in 0 until 32) {
            val cpu = File("/sys/devices/system/cpu/cpu$n")
            if (!cpu.exists()) break
            fun read(name: String) = runCatching { File(cpu, name).readText().trim() }.getOrDefault("?")
            appendLine("cpu$n ${read("cpufreq/cpuinfo_min_freq")}..${read("cpufreq/cpuinfo_max_freq")} kHz capacity ${read("cpu_capacity")}")
        }
        for (d in context.getSystemService(DisplayManager::class.java).displays) {
            appendLine("display ${d.displayId} ${d.name}: ${d.mode}, hdr ${d.isHdr}, wide colour ${d.isWideColorGamut}")
            d.supportedModes.forEach { appendLine("  $it") }
        }
        context.packageManager.systemAvailableFeatures.map { f -> f.name?.let { if (f.version != 0) "$it ${f.version}" else it } ?: "gles ${f.glEsVersion}" }
            .sorted().forEach { appendLine("feature $it") }
    }

    /** Makers add their own switches to Android's camera classes (Samsung's "sem..." members). Names, types and constants only; nothing is called. */
    private fun cameraClasses() = buildString {
        appendLine("hidden members readable: ${PackageSpoof.unlock()}")
        val base = "android.hardware.camera2."
        for (name in listOf("params.OutputConfiguration", "params.SessionConfiguration", "CameraDevice", "impl.CameraDeviceImpl", "CameraManager",
            "CameraCaptureSession", "CaptureRequest", "CaptureRequest\$Builder", "CameraCharacteristics", "params.StreamConfigurationMap", "ICameraDeviceUser")) {
            appendLine("\n== $name")
            val c = runCatching { Class.forName(base + name) }.getOrElse { appendLine("$it"); null } ?: continue
            runCatching { c.declaredFields.sortedBy { it.name } }.getOrDefault(emptyList()).forEach { f ->
                val value = if (java.lang.reflect.Modifier.isStatic(f.modifiers) && (f.type.isPrimitive || f.type == String::class.java))
                    runCatching { f.isAccessible = true; " = ${f.get(null)}" }.getOrDefault("") else ""
                appendLine("${f.type.simpleName} ${f.name}$value")
            }
            runCatching { c.declaredMethods.sortedBy { it.name } }.getOrDefault(emptyList()).forEach { m ->
                appendLine("${m.returnType.simpleName} ${m.name}(${m.parameterTypes.joinToString { it.simpleName }})") }
        }
    }

    private fun gpu(): String {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        EGL14.eglInitialize(display, IntArray(1), 0, IntArray(1), 0)
        val config = arrayOfNulls<EGLConfig>(1)
        EGL14.eglChooseConfig(display, intArrayOf(EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_RENDERABLE_TYPE,
            EGL14.EGL_OPENGL_ES2_BIT, EGL14.EGL_NONE), 0, config, 0, 1, IntArray(1), 0)
        val ctx = EGL14.eglCreateContext(display, config[0], EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0)
        val surface = EGL14.eglCreatePbufferSurface(display, config[0], intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        try {
            check(EGL14.eglMakeCurrent(display, surface, surface, ctx)) { "no GLES 3 context" }
            return listOf(GLES20.GL_VENDOR, GLES20.GL_RENDERER, GLES20.GL_VERSION).joinToString("\n", postfix = "\n") { GLES20.glGetString(it).orEmpty() } +
                "\nEGL:\n" + EGL14.eglQueryString(display, EGL14.EGL_EXTENSIONS).orEmpty().trim().replace(' ', '\n') +
                "\n\nGLES:\n" + GLES20.glGetString(GLES20.GL_EXTENSIONS).orEmpty().trim().replace(' ', '\n') + "\n"
        } finally {
            EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            EGL14.eglDestroySurface(display, surface); EGL14.eglDestroyContext(display, ctx)
        }
    }

    private fun codecs() = MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos.flatMap { c ->
        c.supportedTypes.filter { t -> listOf("video/", "image/").any(t.lowercase()::startsWith) }.map { t ->
            val caps = runCatching { c.getCapabilitiesForType(t) }.getOrNull()
            "${if (c.isEncoder) "encoder" else "decoder"} $t ${c.name}${if (c.isHardwareAccelerated) " hardware" else ""}" +
                (caps?.videoCapabilities?.let { " ${it.supportedWidths}x${it.supportedHeights}" } ?: "") +
                " profiles ${caps?.profileLevels.orEmpty().joinToString(" ") { "${it.profile}/${it.level}" }}"
        }
    }.sorted().joinToString("\n", postfix = "\n")

    private fun cameraApps(context: Context) = listOf("android.media.action.IMAGE_CAPTURE", "android.media.action.STILL_IMAGE_CAMERA").flatMap { action ->
        context.packageManager.queryIntentActivities(Intent(action), 0).map { r ->
            val p = r.activityInfo.packageName
            "$action $p/${r.activityInfo.name} ${runCatching { context.packageManager.getPackageInfo(p, 0).versionName }.getOrNull()}"
        }
    }.distinct().joinToString("\n", postfix = "\n")

    private fun readableFiles() = buildString {
        val name = Regex("cam|isp|remosaic|hdr|sensor|qti|mtk|arcsoft|algo", RegexOption.IGNORE_CASE)
        for (part in listOf("/vendor", "/odm", "/system", "/system_ext", "/product")) {
            for (dir in listOf("etc/camera", "lib64/camera")) File(part, dir).walkTopDown().maxDepth(4).filter(File::isFile).forEach { appendLine("$it ${it.length()}") }
            for (dir in listOf("lib64", "lib64/hw", "framework")) File(part, dir).listFiles().orEmpty()
                .filter { it.isFile && name.containsMatchIn(it.name) }.sorted().forEach { appendLine("$it ${it.length()}") }
            // Vendor libraries an app may load (image algorithms, NPU runtimes).
            File(part, "etc").listFiles().orEmpty().filter { it.name.startsWith("public.libraries") }.forEach {
                appendLine("== $it"); appendLine(runCatching { it.readText() }.getOrDefault("not readable"))
            }
        }
    }

    private fun service(context: Context, cameras: List<CameraApiScan.Camera>) = buildString {
        val manager = context.getSystemService(CameraManager::class.java)
        if (Build.VERSION.SDK_INT >= 30) appendLine("run together: ${runCatching { manager.concurrentCameraIds }.getOrNull()}")
        for (c in cameras) {
            fun <T> get(k: CameraCharacteristics.Key<T>) = runCatching { c.chars.get(k) }.getOrNull()
            appendLine("camera ${c.id}: level ${get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)}, " +
                "capabilities ${get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.joinToString(",")}, " +
                "cfa ${get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)}, white ${get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)}, " +
                "focal ${get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.joinToString(",")}, " +
                "pipeline ${get(CameraCharacteristics.REQUEST_PIPELINE_MAX_DEPTH)}, flash ${get(CameraCharacteristics.FLASH_INFO_AVAILABLE)}" +
                if (Build.VERSION.SDK_INT >= 33) ", torch levels ${get(CameraCharacteristics.FLASH_INFO_STRENGTH_MAXIMUM_LEVEL)}" else "")
            for (use in 1..6) runCatching { c.chars.getRecommendedStreamConfigurationMap(use) }.getOrNull()?.let { map ->
                appendLine("  recommended for use $use: RAW ${map.getOutputSizes(32).orEmpty().joinToString(" ")}")
            }
        }
    }

    /** A phone without the extension service lets every question time out: 5 minutes on a OnePlus. */
    private fun limited(seconds: Long, body: () -> String): String {
        val task = java.util.concurrent.FutureTask(body)
        Thread(task, "probe-limited").apply { isDaemon = true }.start()
        return try { task.get(seconds, java.util.concurrent.TimeUnit.SECONDS) }
            catch (_: java.util.concurrent.TimeoutException) { "no answer within $seconds s\n" }
    }
    private const val EXTENSIONS_S = 15L

    private fun extensions(context: Context, cameras: List<CameraApiScan.Camera>): String {
        if (Build.VERSION.SDK_INT < 31) return "needs Android 12\n"
        val manager = context.getSystemService(CameraManager::class.java)
        return buildString {
            for (c in cameras) try {
                val e = manager.getCameraExtensionCharacteristics(c.id)
                appendLine("camera ${c.id}: ${e.supportedExtensions}")
                for (x in e.supportedExtensions) {
                    for (format in listOf(android.graphics.ImageFormat.JPEG, android.graphics.ImageFormat.YUV_420_888))
                        appendLine("  extension $x format $format: ${runCatching { e.getExtensionSupportedSizes(x, format) }.getOrNull()}")
                    if (Build.VERSION.SDK_INT >= 33) appendLine("  extension $x keys: ${runCatching { e.getAvailableCaptureRequestKeys(x).map { it.name } }.getOrNull()}")
                }
            } catch (t: Throwable) { appendLine("camera ${c.id}: $t") }
        }
    }

    /** The old API prints the HAL's own parameter names: some vendors describe modes only there. */
    @Suppress("DEPRECATION")
    private fun camera1() = buildString {
        for (n in 0 until android.hardware.Camera.getNumberOfCameras()) {
            appendLine("== $n")
            var camera: android.hardware.Camera? = null
            try {
                camera = android.hardware.Camera.open(n)
                camera.parameters.flatten().split(';').sorted().forEach(::appendLine)
            } catch (t: Throwable) { appendLine("$t") } finally { runCatching { camera?.release() } }
        }
    }
}
