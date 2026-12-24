// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Redmi 200 MP burst -> one 50 MP LK-R merge. The root worker writes each 200 MP frame's same-colour 2x2
 * sums (quad50_NN.bin: 8160 x 6120 RAW16, 2x2 Quad blocks, GBRG, black x4, white 4092) and the reference's
 * metadata; LK-R fits those Quad samples themselves (block-CFA merge), with a Quad remosaic of each frame as
 * the Bayer view for alignment, noise and the start image. The Quad frames stay memory-mapped (page cache,
 * not app memory); only the views are allocated.
 */
internal object LapisBlockMerge {
    private const val TAG = "RawLensCamera"
    private const val W = 8160
    private const val H = 6120
    private const val GBRG = 2   // Camera2 SENSOR_INFO_COLOR_FILTER_ARRANGEMENT

    fun save(context: Context, job: File, count: Int, captureTime: Long, outputFormat: CaptureFormat,
             jpeg: JpegOutputSettings, development: RawDevelopmentSettings, cropFactor: Float = 1f): List<String> {
        val sidecar = JSONObject(File(job, "merge-metadata.json").readText())
        val metadata = OfflineBurstMetadata.synthesize(
            sidecar.getJSONObject("container").toString(), sidecar.getJSONObject("frame").toString(), 0, "0").let { m ->
                m.copy(lensShadingAlreadyApplied = sidecar.getJSONObject("frame").optBoolean("lensShadingAlreadyApplied", false),
                    outputCrop = cropFactor)
            }
        require(metadata.imageWidth == W && metadata.imageHeight == H) { "Merge metadata is not 50 MP" }
        val norm = OfflineBurstMetadata.normalizationFor(metadata)
        // Each frame costs one 100 MB view; the output is 50 MP x 12 B. Fewer frames rather than an OOM kill.
        val viewBytes = W.toLong() * H * 2
        val headroom = MergeMemoryBudget.systemHeadroomBytes(context)
        val fit = if (headroom == null) count else ((headroom - W.toLong() * H * 12 - (768L shl 20)) / viewBytes).toInt()
        val frames = minOf(count, maxOf(2, fit))
        if (frames < count) android.util.Log.w(TAG, "200 MP merge: memory for $frames of $count frames " +
            "(headroom ${headroom?.let { MergeMemoryBudget.mb(it.toDouble()) }} MB)")
        val originals = ArrayList<ByteBuffer>(frames)
        val views = ArrayList<RawImageView>(frames)
        try {
            for (k in 0 until frames) {
                val file = File(job, String.format(java.util.Locale.ROOT, "quad50_%02d.bin", k))
                require(file.length() == viewBytes) { "Quad frame ${k + 1} incomplete" }
                val mapped = RandomAccessFile(file, "r").use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, viewBytes) }
                    .order(ByteOrder.LITTLE_ENDIAN)
                originals += mapped
                val source = RawImageView(W, H, ImageFormat.RAW_SENSOR, k.toLong(), Rect(0, 0, W, H), mapped, W * 2, 2, 1)
                views += QuadCrop.remosaic(source, GBRG, levelBlack = norm.blackLevels.average().toFloat(),
                    levelWhite = norm.whiteLevel.toFloat()) ?: error("Quad remosaic failed for frame ${k + 1}")
            }
            val mfsr = MfsrSettings.fromPreferences(context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE).all)
            val settings = LkrMerge.Settings(npuDenoise = mfsr.lkrNpuDenoise, noPrior = mfsr.lkrNoPrior,
                highlightRecovery = mfsr.lkrHighlightRecovery, denoiseStrength = mfsr.lkrDenoiseStrength,
                dctPrior = mfsr.lkrDctPrior, tuning = LkrTuning.overrides(context), blockCfa = mfsr.lkrBlockCfa)
            val merged = AdpfHint.boosted(context) {
                LkrMerge.mergeBlockFrames(context, views.map { it.buffer!! }, originals, 2, W, H, norm, metadata, settings)
            } ?: error("LK-R 200 MP merge failed")
            views.forEach(PhotoBinning::free); views.clear()
            try {
                val out = LkrMergeOutput.save(context, merged, mfsr, List(frames) { metadata },
                    "first frame of the 200 MP burst", outputFormat, jpeg, development, captureTime, "200MP_LK-R")
                android.util.Log.i(TAG, "200 MP LK-R merge: $frames frames -> ${merged.width}x${merged.height} " +
                    "in ${merged.mergeMs} ms: ${out.joinToString()}")
                return out
            } finally { merged.release() }
        } finally {
            views.forEach(PhotoBinning::free)
        }
    }
}
