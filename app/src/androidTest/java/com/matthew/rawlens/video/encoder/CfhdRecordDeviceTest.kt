// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * CineForm takes end to end: real sensor RAW -> record shader -> our Vulkan
 * CFHD encoder -> QuickTime .mov with audio. Two takes: the fused DualGreen
 * path (P210, true 4:2:2) and the superpixel fallback (P010, chroma rows
 * repeated). Files land in external files (`cfhd_<label>.mov`) for host-side
 * ffprobe / ffmpeg decode checks (Android has no CFHD decoder).
 *
 * Opt-in (opens the camera): `-e rawlensCfhd true [-e seconds 5] [-e width 3840]
 * [-e quality FILM_SCAN_1] [-e pcm true] [-e profile BT709|SLOG3|HLG] [-e only p210|p010]
 * [-e codec APV]` (APV = the same take on our APV encoder, for speed comparison).
 */
@RunWith(AndroidJUnit4::class)
class CfhdRecordDeviceTest {
    @Test
    fun recordCineformMov() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensCfhd true to open the camera and record", args.getString("rawlensCfhd") == "true")
        val seconds = args.getString("seconds", "5").toInt().coerceIn(2, 120)
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        for (perm in listOf("CAMERA", "RECORD_AUDIO"))
            instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.$perm").close()
        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = manager.cameraIdList.first { id ->
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        val configs = listOf("p210" to true, "p010" to false).filter { (label, _) ->
            args.getString("only")?.let { it == label } ?: true
        }
        // APV A/B: -e apvHandoff false = wait for the demosaic on the CPU, -e apvPrio high,
        // -e apvCache false = compile the pipelines again
        ApvVideoEncoder.gpuFenceWait = args.getString("apvHandoff") != "false"
        ApvVideoEncoder.highPriority = args.getString("apvPrio") == "high"
        ApvVideoEncoder.pipelineCache = args.getString("apvCache") != "false"
        for ((label, fused) in configs) {
            val file = File(context.cacheDir, "cfhd_$label.mov")  // APV comparison takes: MP4 data, name kept
            file.delete()
            val rec = EncodedVideoRecorder(manager, cameraId, context)
            // -e codec APV: same take on the APV encoder (speed comparison)
            rec.videoCodec = VideoCodec.fromPreference(args.getString("codec") ?: VideoCodec.CINEFORM.name)
            rec.cfhdQuality = CfhdVideoEncoder.Quality.fromPreference(args.getString("quality"))
            args.getString("fps")?.let { rec.fps = it.toInt() }
            args.getString("width")?.let { rec.width = it.toInt() }
            args.getString("height")?.let { rec.height = it.toInt() }
            rec.preferMhc = fused
            // -e demosaic MHC|DUALGREEN for the fused take (default DualGreen, the app default)
            rec.videoDemosaic = if (fused) VideoDemosaic.fromPreference(args.getString("demosaic") ?: VideoDemosaic.DUALGREEN.name)
                else VideoDemosaic.SUPER
            rec.recordingProfile = EncodedVideoProfile.fromName(args.getString("profile"))
            rec.uncompressedAudio = args.getString("pcm") == "true"
            rec.stabEnabled = false
            rec.allowThermalDegrade = false
            rec.start(file)
            SystemClock.sleep(seconds * 1000L)
            val stats = rec.stop()
            Log.i(TAG, "CFHD take [$label] ${rec.width}x${rec.height}@${rec.fps} ${rec.cfhdQuality.label} " +
                "acq=${stats.framesAcquired} graded=${stats.framesGraded} drop=${stats.framesDropped} " +
                "fused=${stats.fusedFrames} starved=${stats.inputStarved} stale=${stats.staleResults} " +
                "copy=${"%.1f".format(stats.copyMsAvg)}/${"%.1f".format(stats.copyMsMax)}ms " +
                "outBufs=${stats.outputBuffers} bytes=${stats.outputBytes} file=${stats.fileBytes} " +
                "mbps=${"%.0f".format(stats.outputBytes * 8.0 / seconds / 1e6)} hasAudio=${stats.hasAudio}")
            val eyeball = File(context.getExternalFilesDir(null), "cfhd_$label.mov")
            if (file.exists()) file.copyTo(eyeball, overwrite = true)
            assertTrue("[$label] no frames graded", stats.framesGraded > 0)
            assertTrue("[$label] no samples", stats.outputBuffers > 0 && file.length() > 0)
            if (fused) assertTrue("[$label] fused path never ran", stats.fusedFrames > 0)
            else assertEquals("[$label] fallback config ran fused", 0, stats.fusedFrames)
            file.delete()
        }
    }

    private companion object { const val TAG = "CfhdRecordTest" }
}
