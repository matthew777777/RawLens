// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/** Develop the remosaiced Bayer through the existing single-frame RAW JPEG path. */
internal object LapisHexaDevelop {
    fun save(context: Context, job: File, width: Int, height: Int, captureTime: Long,
             jpeg: JpegOutputSettings, denoise: DenoiseSettings, cropFactor: Float = 1f): String {
        val sidecar = JSONObject(File(job, "develop-metadata.json").readText())
        val metadata = OfflineBurstMetadata.synthesize(
            sidecar.getJSONObject("container").toString(), sidecar.getJSONObject("frame").toString(), 0, "0").let { m ->
                m.copy(lensShadingAlreadyApplied = sidecar.getJSONObject("frame")
                    .optBoolean("lensShadingAlreadyApplied", false), outputCrop = cropFactor)
            }
        require(metadata.imageWidth == width && metadata.imageHeight == height)
        val source = File(job, "develop-bayer16.bin")
        require(source.length() == width.toLong() * height * 2)
        RandomAccessFile(source, "r").use { input ->
            val bayer = input.channel.map(FileChannel.MapMode.READ_ONLY, 0, source.length())
                .order(ByteOrder.LITTLE_ENDIAN)
            // One-step HGF-U: the worker's network RGB, there only when asked for and when the network ran.
            // Writable copy-on-write mapping: hot pixels are patched in it.
            val rgb = File(job, "develop-rgb.bin").takeIf { it.length() == width.toLong() * height * 4 }?.let { file ->
                RandomAccessFile(file, "r").use { it.channel.map(FileChannel.MapMode.PRIVATE, 0, file.length()) }
            }
            val developer = RawDevelopmentCoordinator(context)
            try {
                val developed = developer.developJpeg(bayer, metadata,
                    RawDevelopmentSettings(denoise = denoise), jpeg, networkRgb = rgb)
                try {
                    return JpegSaver(context).save(developed, metadata, null,
                        captureTimeMillis = captureTime, typeSuffix = "200TO50MP",
                        description = LapisHexaDng.ALGORITHM + "; 200 MP grouped RAW -> 50 MP Bayer CFA; " +
                            "phase fit=" + File(job, "phase-fit-request").isFile())
                } finally { developed.bitmap.recycle(); developed.gainmap?.recycle() }
            } finally { developer.close() }
        }
    }
}
