// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 50 MP single-frame JPEG timing (develop + encode) with per-pass AMaZE profile.
 * `adb push IMG_20261118_160958_996.dng /data/local/tmp/rawlens-e2e/`
 * Variant via instrumentation arg `variant` = default|hl|rcd|hlrcd.
 */
@RunWith(AndroidJUnit4::class)
class Jpeg50mpBenchDeviceTest {
    @Test fun bench50mp() {
        val dng = File(DNG_DIR, DNG_NAME)
        assertTrue("push $DNG_NAME to $DNG_DIR", dng.isFile)
        val variant = InstrumentationRegistry.getArguments().getString("variant") ?: "default"
        // Contiguous 32-row strips starting at 7656 (exiftool).
        val strip = DngStrip(8160, 6120, 7656L, 8160 * 6120 * 2)
        val rawPlane = readStrip(dng, strip)
        val full = frameMetadata(strip.width, strip.height)
        // crop=1: 4080x3060 window around the clipped lamp, small enough for the CPU opposed path.
        val crop = InstrumentationRegistry.getArguments().getString("crop") == "1"
        val metadata = if (!crop) full else full.copy(bufferGeometry = RawBufferGeometry.Supported(
            sensorOriginX = 0, sensorOriginY = 0, processingCrop = RawCrop(1200, 1200, 4080, 3060),
            provenance = "instrumented-dng-crop"))
        val repeats = if (crop) 1 else 3
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val out = JpegOutputSettings().let {
            when (variant) {
                "nohl" -> it.copy(hlReconstruction = false)
                "rcd" -> it.copy(demosaic = JpegDemosaic.RCD)
                "amaze" -> it.copy(demosaic = JpegDemosaic.AMAZE)
                "hgf" -> it.copy(demosaic = JpegDemosaic.HGF)
                "nohlrcd" -> it.copy(hlReconstruction = false, demosaic = JpegDemosaic.RCD)
                else -> it
            }.let { s ->
                when (InstrumentationRegistry.getArguments().getString("sub")) {
                    "420" -> s.copy(chromaSubsampling = JpegChromaSubsampling.YUV_420)
                    "444" -> s.copy(chromaSubsampling = JpegChromaSubsampling.YUV_444)
                    else -> s
                }
            }
        }
        val coordinator = RawDevelopmentCoordinator(context)
        try {
            repeat(repeats) { frame ->
                AmazeProfiler.enabled = frame == 2
                AmazeProfiler.reset()
                val t0 = SystemClock.elapsedRealtime()
                val developed = coordinator.developJpeg(rawPlane, metadata, RawDevelopmentSettings(), out)
                val t1 = SystemClock.elapsedRealtime()
                val file = File(context.getExternalFilesDir(null), "bench_${variant}${InstrumentationRegistry.getArguments().getString("sub") ?: ""}_${if (crop) "crop" else "full"}.jpg")
                ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_CREATE or
                    ParcelFileDescriptor.MODE_TRUNCATE or ParcelFileDescriptor.MODE_WRITE_ONLY).use {
                    NativeJpegEncoder.encode(developed.bitmap, it, developed.settings)
                }
                val t2 = SystemClock.elapsedRealtime()
                Log.i(TAG, "variant=$variant frame=$frame develop=${t1 - t0}ms encode=${t2 - t1}ms " +
                    "total=${t2 - t0}ms bytes=${file.length()} " +
                    (if (AmazeProfiler.enabled) "passes: ${AmazeProfiler.report()}" else ""))
                developed.bitmap.recycle()
                developed.gainmap?.recycle()
            }
        } finally {
            AmazeProfiler.enabled = false
            coordinator.close()
        }
    }

    private data class DngStrip(val width: Int, val height: Int, val offset: Long, val byteCount: Int)

    private fun parseUncompressedStrip(dng: File): DngStrip {
        FileInputStream(dng).use { stream ->
            val header = ByteArray(8)
            readFully(stream, header)
            require(header[0] == 'I'.code.toByte() && header[1] == 'I'.code.toByte()) {
                "Expected little-endian TIFF"
            }
            require(u16(header, 2) == 42) { "Bad TIFF magic" }
            stream.channel.position(u32(header, 4))
            val countBytes = ByteArray(2)
            readFully(stream, countBytes)
            val count = u16(countBytes, 0)
            var width = 0
            var height = 0
            var offset = 0L
            var byteCount = 0
            var compression = -1
            repeat(count) {
                val entry = ByteArray(12)
                readFully(stream, entry)
                val tag = u16(entry, 0)
                val type = u16(entry, 2)
                val value = entry.copyOfRange(8, 12)
                fun scalar(): Long = when (type) {
                    3 -> u16(value, 0).toLong()
                    4 -> u32(value, 0)
                    else -> 0L
                }
                when (tag) {
                    256 -> width = scalar().toInt()
                    257 -> height = scalar().toInt()
                    259 -> compression = scalar().toInt()
                    273 -> offset = scalar()
                    279 -> byteCount = scalar().toInt()
                }
            }
            require(compression == 1) { "Expected uncompressed DNG, got compression=$compression" }
            require(width > 0 && height > 0 && offset > 0 && byteCount == width * height * 2) {
                "Unexpected DNG strip: ${width}x$height offset=$offset bytes=$byteCount"
            }
            return DngStrip(width, height, offset, byteCount)
        }
    }

    private fun readStrip(dng: File, strip: DngStrip): ByteBuffer {
        val out = ByteBuffer.allocateDirect(strip.byteCount).order(ByteOrder.nativeOrder())
        FileInputStream(dng).use { stream ->
            stream.channel.position(strip.offset)
            val chunk = ByteArray(1 shl 20)
            var remaining = strip.byteCount
            while (remaining > 0) {
                val got = stream.read(chunk, 0, minOf(chunk.size, remaining))
                require(got > 0) { "Truncated DNG strip" }
                out.put(chunk, 0, got)
                remaining -= got
            }
        }
        out.flip()
        return out
    }

    private fun frameMetadata(width: Int, height: Int): RawFrameMetadata {
        val fullFrame = IntRectSnapshot(0, 0, width, height)
        return RawFrameMetadata(
            cameraId = "instrumented-dng",
            timestampNanos = 246421605211521L,
            frameNumber = 361L,
            imageWidth = width,
            imageHeight = height,
            imageCrop = fullFrame,
            rawPlaneCount = 1,
            rawPlaneRowStride = width * 2,
            rawPlanePixelStride = 2,
            exifOrientation = 1,
            sensorOrientationDegrees = 0,
            sensitivityIso = 100,
            exposureTimeNanos = 2197802L,
            frameDurationNanos = 33333333L,
            rollingShutterSkewNanos = null,
            cfaPattern = BayerPattern.GBRG,
            rawDevelopmentUnsupportedReason = null,
            blackLevels = ImmutableFloatValues(floatArrayOf(64f, 64f, 64f, 64f)),
            blackLevelSource = BlackLevelSource.STATIC,
            whiteLevel = 1023f,
            whiteLevelSource = WhiteLevelSource.STATIC,
            pixelArraySize = width to height,
            activeArray = fullFrame,
            preCorrectionActiveArray = fullFrame,
            rawCropRegion = null,
            bufferGeometry = RawBufferGeometry.Supported(
                sensorOriginX = 0,
                sensorOriginY = 0,
                processingCrop = RawCrop(0, 0, width, height),
                provenance = "instrumented-dng"
            ),
            lensShadingAlreadyApplied = false,
            // Synthetic radial 17x13 map (1.0 centre -> ~2.0 corners): real captures carry one.
            lensShadingMap = LensShadingSnapshot(13, 17, ImmutableFloatValues(FloatArray(13 * 17 * 4) { i ->
                val cell = i / 4; val x = (cell % 17) / 16f - 0.5f; val y = (cell / 17) / 12f - 0.5f
                1f + 2f * (x * x + y * y)
            })),
            hotPixels = emptyList(),
            wbGains = null,
            neutralColorPoint = ImmutableDoubleValues(doubleArrayOf(0.551724, 1.0, 0.641604)),
            colorCorrectionTransform = null,
            colorMatrix1 = null,
            colorMatrix2 = null,
            cameraCalibration1 = null,
            cameraCalibration2 = null,
            forwardMatrix1 = ImmutableDoubleValues(doubleArrayOf(0.673141, 0.195038, 0.096024, 0.276184, 0.818207, -0.094406, 0.021652, -0.232452, 1.036011)),
            forwardMatrix2 = null,
            referenceIlluminant1 = null,
            referenceIlluminant2 = null,
            noiseProfile = null,
            sensorPixelMode = null,
            rawBinningFactorUsed = false,
            activePhysicalCameraId = null
        )
    }

    private fun readFully(stream: FileInputStream, buffer: ByteArray) {
        var at = 0
        while (at < buffer.size) {
            val got = stream.read(buffer, at, buffer.size - at)
            require(got > 0) { "Truncated TIFF header" }
            at += got
        }
    }

    private fun u16(bytes: ByteArray, at: Int): Int =
        (bytes[at].toInt() and 0xff) or ((bytes[at + 1].toInt() and 0xff) shl 8)

    private fun u32(bytes: ByteArray, at: Int): Long =
        (u16(bytes, at) or (u16(bytes, at + 2) shl 16)).toLong() and 0xffffffffL

    private companion object {
        const val TAG = "Jpeg50Bench"
        const val DNG_DIR = "/data/local/tmp/rawlens-e2e"
        const val DNG_NAME = "IMG_20261118_160958_996.dng"
    }
}
