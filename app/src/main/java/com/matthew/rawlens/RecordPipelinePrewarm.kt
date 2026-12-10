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
 * tap on the record button. Main thread only; runs once per process.
 */
internal object RecordPipelinePrewarm {
    private enum class State { IDLE, RUNNING, DONE }
    private var state = State.IDLE
    private var waiting: (() -> Unit)? = null

    /** Starts the work if it has not run yet. True while it is still running. */
    fun start(context: Context): Boolean {
        if (state == State.IDLE && VfVulkan.available) {
            state = State.RUNNING
            val app = context.applicationContext
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT)
                val from = SystemClock.elapsedRealtime()
                val result = try { build(app) } catch (e: Exception) { e.message } catch (e: LinkageError) { e.message }
                Log.i("EncodedVideo", "recorder prewarm result=$result ms=${SystemClock.elapsedRealtime() - from}")
                Handler(Looper.getMainLooper()).post {
                    // A failure is not final: the take builds the same things itself.
                    state = State.DONE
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

    private fun build(context: Context): Int {
        fun asset(path: String) = context.assets.open(path).use { it.readBytes() }
        VfVulkan.setPipelineCachePathNative(VulkanPipelineCache.pathFor(context.cacheDir, VulkanPipelineCache.HOST_VF))
        return VfVulkan.prewarmRecordNative(arrayOf(
            asset("shaders/vf/vf_superpixel_linear.spv"),
            asset("shaders/vf/vf_superpixel_f16.spv"),
            asset("shaders/vf/vf_videograde.spv"),
            asset(VfVideoGrade.recordAsset("shaders/vf/vf_gradeyuv.spv", false)),
            asset(VfVideoGrade.recordAsset(VfVideoGrade.fusedAsset(f16Math = false), false)),
            asset("shaders/vf/vf_p010preview.spv"),
        ))
    }
}
