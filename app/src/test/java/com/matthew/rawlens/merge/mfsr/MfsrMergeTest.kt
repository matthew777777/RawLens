// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class MfsrMergeTest {
    private fun offlineMetadata(index: Int, gains: FloatArray?): RawFrameMetadata {
        // 16x16 still (black 64, white 1023); a 1x1 map covers the frame
        // with one gain per channel.
        return RawFrameMetadata(
            cameraId = "0", timestampNanos = 1000L + index, frameNumber = index.toLong(),
            imageWidth = 16, imageHeight = 16,
            imageCrop = IntRectSnapshot(0, 0, 16, 16), rawPlaneCount = 1, rawPlaneRowStride = 32,
            rawPlanePixelStride = 2, exifOrientation = 1, sensorOrientationDegrees = 0,
            sensitivityIso = 100, exposureTimeNanos = 10_000_000, frameDurationNanos = null,
            rollingShutterSkewNanos = 0, cfaPattern = BayerPattern.RGGB,
            rawDevelopmentUnsupportedReason = null,
            blackLevels = ImmutableFloatValues(floatArrayOf(64f, 64f, 64f, 64f)),
            blackLevelSource = BlackLevelSource.STATIC, whiteLevel = 1023f,
            whiteLevelSource = WhiteLevelSource.STATIC, pixelArraySize = 16 to 16,
            activeArray = IntRectSnapshot(0, 0, 16, 16), preCorrectionActiveArray = null,
            rawCropRegion = null, bufferGeometry = RawBufferGeometry.Supported(0, 0, RawCrop(0, 0, 16, 16), "test"),
            lensShadingAlreadyApplied = false,
            lensShadingMap = gains?.let { LensShadingSnapshot(1, 1, ImmutableFloatValues(it)) },
            hotPixels = emptyList(), wbGains = null,
            neutralColorPoint = ImmutableDoubleValues(doubleArrayOf(1.0, 1.0, 1.0)),
            colorCorrectionTransform = null,
            colorMatrix1 = null, colorMatrix2 = null, cameraCalibration1 = null, cameraCalibration2 = null,
            forwardMatrix1 = null, forwardMatrix2 = null,
            referenceIlluminant1 = null, referenceIlluminant2 = null, noiseProfile = null,
            sensorPixelMode = null, rawBinningFactorUsed = false, activePhysicalCameraId = null,
            aperture = null, focalLengthMm = null, flashFired = false
        )
    }

    private fun offlineFrame(index: Int, gains: FloatArray?, level: Int = 512): OfflineBurstFrame {
        // Constant RAW level: normalized (512-64)/(1023-64) = 448/959.
        // An all-2.0 map must double every value exactly (x2 is exact
        // in float); mapless frames stay untouched.
        val w = 16
        val h = 16
        val shorts = ShortArray(w * h) { level.toShort() }
        val bytes = java.nio.ByteBuffer.allocate(w * h * 2).order(java.nio.ByteOrder.nativeOrder())
        bytes.asShortBuffer().put(shorts)
        bytes.rewind()
        val metadata = offlineMetadata(index, gains)
        return OfflineBurstFrame(
            bytes, w, h, w * 2, 1000L + index, 10000000L, 100,
            metadata, metadata.normalizationOrNull()
                ?: throw AssertionError("test metadata has no normalization")
        )
    }

    /** C19: frames enter the merge unshaded (raw sensor noise); shading is applied to the merged RGB. */
    @Test fun prepareDecodedLeavesShadingForAfterTheMerge() {
        val twos = floatArrayOf(2f, 2f, 2f, 2f)
        val ordered = MfsrMerge.prepareDecoded(
            listOf(offlineFrame(0, twos), offlineFrame(1, twos), offlineFrame(2, null))
        ) ?: throw AssertionError("prepareDecoded returned null")
        assertEquals(3, ordered.size)
        val plain = 448f / 959f
        for (decoded in ordered) assertEquals("frames stay unshaded", plain, decoded.cfa().values[0], 1e-6f)
    }

    @Test fun offlineSnapshotBuildInterleavesAndValidates() {
        // Four nested R/Gr/Gb/B planes interleave into Camera2
        // map order; shape/value defects throw (the JSON shell nulls).
        val planes = listOf(listOf(2.0), listOf(3.0), listOf(4.0), listOf(5.0))
        val snap = OfflineBurstMetadata.buildSnapshot(1, 1, BayerPattern.RGGB, planes)
        assertEquals(1, snap.rows)
        assertEquals(1, snap.columns)
        assertArrayEquals(floatArrayOf(2f, 3f, 4f, 5f), snap.gains.toFloatArray(), 0f)
        val gbrg = OfflineBurstMetadata.buildSnapshot(1, 1, BayerPattern.GBRG, planes)
        assertArrayEquals(floatArrayOf(2f, 4f, 3f, 5f), gbrg.gains.toFloatArray(), 0f)
        assertThrows(IllegalArgumentException::class.java) {
            OfflineBurstMetadata.buildSnapshot(1, 1, BayerPattern.RGGB, planes.take(3))
        }
        assertThrows(IllegalArgumentException::class.java) {
            OfflineBurstMetadata.buildSnapshot(
                1, 1, BayerPattern.RGGB, listOf(listOf(0.5), listOf(2.0), listOf(2.0), listOf(2.0))
            )
        }
    }

    /** Row-cached shading == per-pixel gainAt, at 2x (gains shared by 2x2 blocks), 1x and a zoom crop. */
    @Test fun applyShadingMappedMatchesPerPixel() {
        val rng = java.util.Random(9)
        val model = LensShadingModel(5, 7, FloatArray(5 * 7 * 4) { 1f + 2f * rng.nextFloat() }, IntRectSnapshot(0, 0, 40, 30))
        val wb = floatArrayOf(2f, 1f, 1.6f)
        for ((k, origin) in listOf(0.5f to 0, 1f to 0, 0.37f to 5, 2.1f to -3)) {
            val w = 23; val h = 17
            val data = FloatArray(w * h * 3) { 1.3f * rng.nextFloat() }
            val got = java.nio.FloatBuffer.wrap(data.copyOf())
            MfsrMerge.applyShadingMapped(got, w, h, model, origin, origin, k, k, wb, 1f)
            for (y in 0 until h) for (x in 0 until w) {
                val sxx = (origin + (x + 0.5f) * k).toInt(); val syy = (origin + (y + 0.5f) * k).toInt()
                // per-pixel reference: gains looked up for this pixel alone
                val gR = model.gainAt(sxx, syy, CfaColor.RED)
                val gG = 0.5f * (model.gainAt(sxx, syy, CfaColor.GREEN, 0) + model.gainAt(sxx, syy, CfaColor.GREEN, 1))
                val gB = model.gainAt(sxx, syy, CfaColor.BLUE)
                val i = 3 * (y * w + x)
                val expected = MfsrMerge.shadeForTest(data[i], data[i + 1], data[i + 2], gR, gG, gB, wb, 1f)
                for (c in 0..2) org.junit.Assert.assertEquals("k=$k ($x,$y,$c)", expected[c], got.get(i + c), 0f)
            }
        }
    }

    /** Bracket weights come from the frame metadata (physical sensor, real ISO), not the logical result. */
    @Test fun lkrBracketExposuresComeFromMetadata() {
        val base = offlineMetadata(0, null)
        val short = offlineMetadata(1, null).copy(exposureTimeNanos = 2_500_000)
        val ex = LkrMerge.hdrExposures(listOf(base, base, short))!!
        org.junit.Assert.assertEquals(0.25f, ex[2] / ex[0], 1e-6f)
        org.junit.Assert.assertNull(LkrMerge.hdrExposures(listOf(base, base)))
        org.junit.Assert.assertNull(LkrMerge.hdrExposures(listOf(base, short.copy(sensitivityIso = null))))
    }
}
