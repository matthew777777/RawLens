// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Headless cross-device matrix (no UI): BT709/SLOG3/HLG x 1080p/4K x
 * 24/30fps direct through [EncodedVideoRecorder], plus a stab warp pass on
 * one BT709 take. Each case either records a playable file or fails
 * with the negotiated error; outcomes are collected and asserted once
 * so one case never hides the rest.
 *
 * Opt-in (opens the camera): `-e rawlensEncodedVideoMatrix true
 * [-e seconds 5]`. Audio off for determinism; stab on for the warp case.
 */
@RunWith(AndroidJUnit4::class)
class EncodedVideoMatrixDeviceTest {
    data class Case(
        val profile: EncodedVideoProfile,
        val width: Int,
        val height: Int,
        val fps: Int,
    ) {
        val label = "${profile.name}_${width}x${height}_${fps}fps"
    }

    @Test fun runMatrix() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e rawlensEncodedVideoMatrix true to open the camera and record",
            args.getString("rawlensEncodedVideoMatrix") == "true"
        )
        val seconds = args.getString("seconds", "5").toInt().coerceIn(3, 10)
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation
            .executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()

        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = manager.cameraIdList.first { id ->
            manager.getCameraCharacteristics(id)
                .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        val failures = ArrayList<String>()
        var warpSource: File? = null
        var warpSidecar: File? = null

        val cases = listOf(
            Case(EncodedVideoProfile.BT709, 1920, 1080, 24),
            Case(EncodedVideoProfile.BT709, 1920, 1080, 30),
            Case(EncodedVideoProfile.BT709, 2560, 1440, 24),
            Case(EncodedVideoProfile.BT709, 2560, 1440, 30),
            Case(EncodedVideoProfile.BT709, 3840, 2160, 24),
            Case(EncodedVideoProfile.BT709, 3840, 2160, 30),
            Case(EncodedVideoProfile.SLOG3, 1920, 1080, 30),
            Case(EncodedVideoProfile.HLG, 1920, 1080, 30),
            Case(EncodedVideoProfile.SLOG3, 2560, 1440, 30),
            Case(EncodedVideoProfile.HLG, 2560, 1440, 30),
        )
        for (c in cases) {
            val file = File(context.cacheDir, "matrix_${c.label}.mp4")
            if (file.exists()) file.delete()
            val rec = EncodedVideoRecorder(manager, cameraId, context)
            rec.audioEnabled = false
            rec.width = c.width
            rec.height = c.height
            rec.fps = c.fps
            rec.bitrate = EncodedVideoProbe.defaultBitrateFor(c.width, c.height)
            rec.recordingProfile = c.profile
            try {
                rec.start(file)
                repeat(seconds * 2) { SystemClock.sleep(500) }
                val stats = rec.stop()
                val ok = file.exists() && file.length() > 0 && stats.framesGraded > 0
                Log.i(
                    TAG, "MATRIX ${c.label} recorded=${file.length()}B " +
                        "graded=${stats.framesGraded} dropped=${stats.framesDropped} " +
                        "degraded=${stats.degradedFrames} errors=${stats.frameErrors} " +
                        "10bit=${stats.true10Bit} profile=${stats.profile}"
                )
                if (!ok) {
                    failures += "${c.label}: empty file or no graded frames"
                    continue
                }
                if (c == Case(EncodedVideoProfile.BT709, 1920, 1080, 30) &&
                    stats.hasStabGyro
                ) {
                    warpSource = file
                    warpSidecar = File(
                        file.parent,
                        file.nameWithoutExtension + StabSidecar.FILE_SUFFIX
                    )
                }
            } catch (e: Exception) {
                val expectFail = c.profile != EncodedVideoProfile.BT709
                Log.i(TAG, "MATRIX ${c.label} start failed: ${e.message}")
                if (!expectFail || !e.message.orEmpty().contains("10-bit")) {
                    failures += "${c.label}: unexpected failure: ${e.message}"
                }
                try {
                    rec.stop()
                } catch (_: Exception) {
                }
            }
        }

        val src = warpSource
        val side = warpSidecar
        if (src != null && side != null && side.isFile) {
            val out = File(context.cacheDir, "matrix_warp_1080p30.mp4")
            if (out.exists()) out.delete()
            val report = EncodedVideoStabilizer(context).stabilize(
                src, side, out, EncodedVideoProfile.BT709
            ) { done, total ->
                if (done % 30 == 0) Log.i(TAG, "MATRIX warp $done/$total")
            }
            Log.i(
                TAG, "MATRIX warp ok=${report.ok} decoded=${report.framesDecoded} " +
                    "warped=${report.framesWarped} degraded=${report.framesDegraded} " +
                    "bytes=${report.outputBytes} error=${report.error}"
            )
            if (!report.ok || !out.isFile || out.length() == 0L) {
                failures += "warp: ok=${report.ok} error=${report.error}"
            }
        } else {
            failures += "warp: no BT709 take with gyro sidecar to warp"
        }

        assertTrue(
            "matrix failures:\n" + failures.joinToString("\n"),
            failures.isEmpty()
        )
    }

    /** Two short 4K takes as the app makes them, first-take tests included: 10-bit, then 8-bit with every new option. */
    @Test fun shortTakes() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("rawlensEncodedVideoMatrix") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = manager.cameraIdList.first { id ->
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        // -e live true: one 10-bit take, stabilized while it records.
        val live = args.getString("live") == "true"
        val problems = ArrayList<String>()
        for ((name, bits8, options) in listOf(Triple("ten", false, VideoEncodingOptions()),
            Triple("eight", true, VideoEncodingOptions(realTiming = true, keyFrameS = 0.5f, fullRange = true))).take(if (live) 1 else 2)) {
            val file = File(context.getExternalFilesDir(null), "short_$name.mp4").apply { delete() }
            val rec = EncodedVideoRecorder(manager, cameraId, context)
            rec.audioEnabled = false
            rec.stabEnabled = live
            rec.stabLiveRequested = live
            rec.width = 3840; rec.height = 2160; rec.fps = 30
            rec.bitrate = EncodedVideoProbe.defaultBitrateFor(3840, 2160)
            rec.force8Bit = bits8
            rec.encoding = options
            // The app compiles the GPU programs before it lets anyone record; an empty cache would eat the take.
            val ready = java.util.concurrent.CountDownLatch(1)
            val compileFrom = SystemClock.elapsedRealtime()
            instrumentation.runOnMainSync {
                RecordPipelinePrewarm.start(context, RecordPipelinePrewarm.Take(
                    forGpuEncoder = false, bakeLut = false,
                    cfaRed = manager.getCameraCharacteristics(cameraId).get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: -1,
                    width = rec.width, height = rec.height, profileId = EncodedVideoProfile.BT709.wireId,
                    guard = true, chroma422 = false, eightBit = bits8, stabilized = live))
                RecordPipelinePrewarm.whenReady { ready.countDown() }
            }
            ready.await(60, java.util.concurrent.TimeUnit.SECONDS)
            Log.i(TAG, "SHORT $name BEGIN compileMs=${SystemClock.elapsedRealtime() - compileFrom}")
            try {
                val from = SystemClock.elapsedRealtime()
                rec.start(file)
                val startMs = SystemClock.elapsedRealtime() - from
                SystemClock.sleep(if (live) 8_000 else 3_500)
                val st = rec.stop()
                Log.i(TAG, "SHORT $name startMs=$startMs size=${rec.width}x${rec.height} acq=${st.framesAcquired} graded=${st.framesGraded} drop=${st.framesDropped} " +
                    "live=${live && !rec.stabLiveUnavailable} degraded=${st.degradedFrames} errors=${st.frameErrors} tenBit=${st.true10Bit} bytes=${file.length()}")
                val r = android.media.MediaMetadataRetriever()
                try {
                    r.setDataSource(file.absolutePath)
                    checkNotNull(r.getFrameAtTime(500_000)) { "no picture comes back" }.recycle()
                } finally { r.release() }
            } catch (e: Throwable) {
                Log.e(TAG, "SHORT $name FAILED", e)
                problems += "$name: ${e.message}"
                runCatching { rec.stop() }
            }
        }
        assertTrue(problems.joinToString("; "), problems.isEmpty())
    }

    /** The copy stabilized after the take keeps its frame times, levels and key frames. */
    @Test fun stabilizedCopyKeepsTheOptions() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("rawlensEncodedVideoMatrix") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = manager.cameraIdList.first { id ->
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        val dir = context.getExternalFilesDir(null)!!
        val source = File(dir, "options_take.mp4")
        val copy = File(dir, "options_copy.mp4").apply { delete() }
        val rec = EncodedVideoRecorder(manager, cameraId, context)
        rec.audioEnabled = false
        rec.width = 1920; rec.height = 1080; rec.fps = 30
        rec.bitrate = EncodedVideoProbe.defaultBitrateFor(1920, 1080)
        rec.stabEnabled = true
        rec.force8Bit = args.getString("bits") == "8"
        rec.encoding = VideoEncodingOptions(realTiming = true, keyFrameS = 0.5f, fullRange = true)
        rec.start(source)
        SystemClock.sleep(4_000)
        rec.stop()
        val report = EncodedVideoStabilizer(context).stabilize(source,
            File(dir, source.nameWithoutExtension + StabSidecar.FILE_SUFFIX), copy, EncodedVideoProfile.BT709)
        assertTrue("stabilizer: ${report.error}", report.ok)
        fun times(f: File): List<Long> = android.media.MediaExtractor().run {
            setDataSource(f.absolutePath); selectTrack(0)
            generateSequence(sampleTime.takeIf { it >= 0 }) { if (advance()) sampleTime else null }.toList().also { release() }
        }
        val (a, b) = times(source) to times(copy)
        Log.i(TAG, "OPTIONS frames ${a.size} / ${b.size} gaps ${a.zipWithNext { x, y -> y - x }.let { "${it.min()}..${it.max()}" }}")
        assertTrue("frame times moved", a.size == b.size && a.zip(b).all { (x, y) -> kotlin.math.abs(x - y) <= 12 })
    }

    companion object {
        private const val TAG = "LogMatrixDevice"
    }
}
