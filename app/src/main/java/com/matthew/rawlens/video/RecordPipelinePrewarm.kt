// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.util.Log

/**
 * Compiles the Encoded Video GPU programs in the background when video mode
 * opens. From an empty cache (first take after an install or update) they need
 * ~7 s on a Mali-G615, and that used to happen on the main thread after the
 * tap on the record button. Main thread only; runs once per process for each
 * kind of take ([Take]), so a changed setting is prepared before it is recorded.
 */
internal object RecordPipelinePrewarm {
    private enum class State { IDLE, RUNNING, DONE }
    private var state = State.IDLE
    private val built = HashSet<Take>()

    /** What decides which GPU programs a take binds. [cfaRed] -1 = unknown sensor pattern. */
    data class Take(
        val forGpuEncoder: Boolean, val bakeLut: Boolean, val cfaRed: Int, val width: Int, val height: Int,
        val profileId: Int, val guard: Boolean, val chroma422: Boolean,
        /** Pictures go to the encoder as NV12; with [stabilized] the warp writes them, else the develop pass. */
        val eightBit: Boolean = false, val stabilized: Boolean = false,
    )
    private var waiting: (() -> Unit)? = null
    private var running: Take? = null
    /** Asked for while another kind was still compiling; built right after it. */
    private var next: Take? = null

    /** The settings [Take] comes from: changing one prepares the new kind at once, not at the tap on record. */
    val SETTINGS = setOf(MainActivity.KEY_VIDEO_CODEC, MainActivity.KEY_VIDEO_BIT_DEPTH, MainActivity.KEY_ENCODED_VIDEO_RES,
        MainActivity.KEY_ENCODED_VIDEO_PROFILE, MainActivity.KEY_VIDEO_DEMOSAIC, MainActivity.KEY_VIDEO_DG_GUARD,
        MainActivity.KEY_VIDEO_STAB_OUTPUT, VideoEncodingOptions.KEY_DIRECT)

    /** Starts the work if it has not run for [take] yet. True while it is still running. */
    fun start(context: Context, take: Take): Boolean {
        if (state == State.RUNNING) next = take.takeIf { it != running && it !in built }
        else if (take !in built && VfVulkan.available) {
            state = State.RUNNING
            running = take
            val app = context.applicationContext
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT)
                val from = SystemClock.elapsedRealtime()
                val result = try { build(app, take) } catch (e: Exception) { e.message } catch (e: LinkageError) { e.message }
                Log.i("EncodedVideo", "recorder prewarm result=$result ms=${SystemClock.elapsedRealtime() - from}")
                Handler(Looper.getMainLooper()).post {
                    // Also after a failure: the take builds the same things itself.
                    built += take
                    state = State.DONE
                    val then = next.also { next = null }
                    if (then != null && start(app, then)) return@post
                    waiting?.also { waiting = null }?.invoke()
                }
            }, "EncodedVideoPrewarm").start()
        }
        return state == State.RUNNING
    }

    /** Runs [action] once when the running work ends (the latest request wins). */
    fun whenReady(action: () -> Unit) {
        if (state == State.RUNNING) waiting = action else action()
    }

    private fun build(context: Context, take: Take): Int {
        fun asset(path: String) = context.assets.open(path).use { it.readBytes() }
        val develop8 = take.eightBit && !take.stabilized
        VfVulkan.setPipelineCachePathNative(VulkanPipelineCache.pathFor(context.cacheDir, VulkanPipelineCache.HOST_VF))
        return VfVulkan.prewarmRecordNative(arrayOf(
            asset("shaders/vf/vf_superpixel_linear.spv"),
            asset("shaders/vf/vf_superpixel_f16.spv"),
            asset("shaders/vf/vf_videograde.spv"),
            asset(VfVideoGrade.recordAsset("shaders/vf/vf_gradeyuv.spv", take.bakeLut, develop8)),
            asset(VfVideoGrade.recordAsset(VfVideoGrade.fusedAsset(f16Math = false), take.bakeLut, develop8)),
            asset(VfVideoGrade.recordAsset("shaders/vf/vf_p010preview.spv", false, develop8)),
            asset(VfVideoGrade.recordAsset("shaders/vf/vf_stablive.spv", false, take.eightBit)),
        ), take.bakeLut, intArrayOf(take.cfaRed, CROP_W, CROP_H, take.width, take.height, take.profileId,
            if (take.guard) 1 else 0, if (take.chroma422) 1 else 0), take.forGpuEncoder, develop8, take.eightBit)
    }

    /** The sensor crop nearly every take develops from ([EncodedVideoLadder]). */
    private const val CROP_W = 3840
    private const val CROP_H = 2160
}

/** The take the current video settings would record. */
internal fun MainActivity.recordPipelineTake(): RecordPipelinePrewarm.Take {
    val codec = videoCodecPref()
    val profile = encodedVideoProfile()
    val res = encodedVideoResPref()
    val manager = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
    // Camera2 numbers RGGB, GRBG, GBRG, BGGR 0..3 = where the red pixel sits in the 2x2 cell.
    val red = if (videoDemosaic() != VideoDemosaic.DUALGREEN) -1 else runCatching {
        videoCameraInfo(manager)?.first?.let { resolveVideoCameraRoute(manager, it) }?.characteristics
            ?.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
    }.getOrNull()?.takeIf { it in 0..3 } ?: -1
    return RecordPipelinePrewarm.Take(
        forGpuEncoder = codec.isOwnGpu,
        bakeLut = profile == EncodedVideoProfile.SLOG3 && EncodedVideoLutLibrary(this).bakes,
        cfaRed = red, width = res.width, height = res.height, profileId = profile.wireId,
        guard = videoDualGreenGuardPref(), chroma422 = codec == VideoCodec.APV || codec == VideoCodec.CINEFORM,
        eightBit = ZeroCopyPlan.expects8Bit(this, codec, videoBitDepthPref() == 8, profile, res.width, res.height,
            encodedVideoFpsPref(), direct = VideoEncodingOptions.load(lensPreferences()).direct),
        stabilized = stabOutputMode() == StabOutputMode.LIVE)
}
