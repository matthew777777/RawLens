// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import kotlin.random.Random

/**
 * Research 2026-12-04: LK-R prior speed through LiteRT CompiledModel (MediaTek NeuroPilot dispatch), the
 * replacement for the NNAPI path. Build with -PlkrCheck -PlitertNpu (LiteRT is never in the shipped app).
 *   adb push *.tflite libLiteRtDispatch_MediaTek.so libLiteRtCompilerPlugin_MediaTek.so /data/local/tmp/npu/
 *   adb shell am instrument -w -e class com.matthew.rawlens.LiteRtNpuDeviceTest \
 *     [-e npuModels one_,unet_] [-e npuAcc npu,gpu,cpu] [-e npuRuns 10] com.matthew.rawlens.lkrcheck.test/androidx.test.runner.AndroidJUnitRunner
 * Results: logcat tag RawLensNpuTest. Dispatch libraries are copied into the app's own files dir (apps may not
 * load from /data/local/tmp).
 */
@RunWith(AndroidJUnit4::class)
class LiteRtNpuDeviceTest {
    @Test
    fun npuTiming() {
        val args = InstrumentationRegistry.getArguments()
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(args.getString("npuDir") ?: "/data/local/tmp/npu")
        val wanted = (args.getString("npuModels") ?: "").split(',').filter { it.isNotEmpty() }
        val accs = (args.getString("npuAcc") ?: "npu").split(',').map {
            when (it) { "gpu" -> Accelerator.GPU; "cpu" -> Accelerator.CPU; else -> Accelerator.NPU }
        }
        val runs = args.getString("npuRuns")?.toIntOrNull() ?: 10
        val lib = File(ctx.filesDir, "npu_lib").apply { mkdirs() }
        dir.listFiles { f -> f.name.endsWith(".so") }?.forEach { it.copyTo(File(lib, it.name), overwrite = true) }
        val env = Environment.create(mapOf(
            Environment.Option.DispatchLibraryDir to lib.absolutePath,
            Environment.Option.CompilerPluginLibraryDir to lib.absolutePath))
        Log.i(TAG, "accelerators ${env.getAvailableAccelerators()} libs ${lib.list()?.toList()}")
        val models = dir.listFiles { f -> f.name.endsWith(".tflite") }!!.sortedBy { it.name }
            .filter { m -> wanted.isEmpty() || wanted.any { m.name.startsWith(it) } }
        for (mf in models) for (acc in accs) {
            try {
                val t0 = SystemClock.elapsedRealtime()
                val cm = CompiledModel.create(mf.absolutePath, CompiledModel.Options(acc).disableAutoFallbackToCpu(), env)
                val tCompile = SystemClock.elapsedRealtime() - t0
                val ins = cm.createInputBuffers()
                val outs = cm.createOutputBuffers()
                val n = ins[0].readFloat().size
                val rnd = Random(1)
                // Real packed tile from the Mac (npuDir/input.f32, little-endian float32) when present, else random.
                val inFile = File(dir, "input.f32")
                val input = if (inFile.length() == n * 4L) {
                    val bb = java.nio.ByteBuffer.wrap(inFile.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    FloatArray(n).also { bb.get(it) }
                } else FloatArray(n) { rnd.nextFloat() * 3f - 2f }
                repeat(2) { ins[0].writeFloat(input); cm.run(ins, outs) }
                val wall = LongArray(runs); val nat = LongArray(runs)
                var sum = 0.0
                repeat(runs) { r ->
                    val a = System.nanoTime()
                    ins[0].writeFloat(input)
                    cm.run(ins, outs)
                    val o = outs[0].readFloat()
                    wall[r] = System.nanoTime() - a
                    nat[r] = cm.lastNativeInferenceDurationNanoseconds
                    sum += o[o.size / 2]
                }
                wall.sort(); nat.sort()
                val out = outs[0].readFloat()
                val ob = java.nio.ByteBuffer.allocate(out.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                ob.asFloatBuffer().put(out)
                File(ctx.getExternalFilesDir(null), "${mf.name}_$acc.out.f32").writeBytes(ob.array())
                Log.i(TAG, "%-34s %s: compile %d ms | median run %.1f ms (native %.1f ms, min %.1f) | in %d floats chk %.3f".format(
                    mf.name, acc, tCompile, wall[runs / 2] / 1e6, nat[runs / 2] / 1e6, wall[0] / 1e6, n, sum))
                ins.forEach { it.close() }; outs.forEach { it.close() }; cm.close()
            } catch (e: Throwable) {
                Log.w(TAG, "${mf.name} $acc: FAILED ${e.javaClass.simpleName}: ${e.message?.take(300)}")
            }
        }
        env.close()
    }

    private companion object { const val TAG = "RawLensNpuTest" }
}
