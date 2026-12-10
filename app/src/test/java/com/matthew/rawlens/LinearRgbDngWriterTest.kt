// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.BeforeClass
import org.junit.Test
import org.mockito.Mockito.mock
import org.mockito.Mockito.`when`
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class LinearRgbDngWriterTest {
    companion object {
        @BeforeClass @JvmStatic
        fun assumeHostDngLib() = HostDngLib.assumeAvailable()
    }

    // ---- quantization policy ----

    @Test fun quantizationScaleAndClippingAreDocumented() {
        assertEquals(65535.0, LinearRgbDngWriter.QUANTIZATION_SCALE, 0.0)
        assertEquals(4096, LinearRgbDngWriter.BLACK_PEDESTAL)
        assertEquals(4096, LinearRgbDngWriter.quantize(0f))
        assertEquals(65535, LinearRgbDngWriter.quantize(1f))
        assertEquals(34816, LinearRgbDngWriter.quantize(0.5f))
        // Shadow noise below zero stays below the pedestal instead of clipping to 0.
        assertEquals(2867, LinearRgbDngWriter.quantize(-0.02f))
        assertEquals(0, LinearRgbDngWriter.quantize(-0.25f))
        assertEquals(65535, LinearRgbDngWriter.quantize(1.5f))
    }

    @Test fun quantizationRejectsNonFinite() {
        assertThrows(IllegalArgumentException::class.java) { LinearRgbDngWriter.quantize(Float.NaN) }
        assertThrows(IllegalArgumentException::class.java) {
            LinearRgbDngWriter.quantize(Float.POSITIVE_INFINITY)
        }
    }

    @Test fun tripletsDropAlphaAtTheBoundary() {
        val rgba = floatArrayOf(0.1f, 0.2f, 0.3f, 1f, 0.4f, 0.5f, 0.6f, 1f)
        assertArrayEquals(
            floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f),
            MergedLinearRgb.toTriplets(rgba), 0f
        )
    }

    @Test fun tripletsAreIdenticalAtAnyWorkerCount() {
        // Threading contract: shards cover disjoint pixels with the serial
        // index math untouched, so the repack must agree bitwise.
        var s = 999L
        val rgba = FloatArray(4 * 1024) {
            s = (s * 1103515245 + 12345) % 2147483648
            (s % 10000) / 10000f
        }
        ShardWorkers.overrideCount = 1
        val serial = try {
            MergedLinearRgb.toTriplets(rgba)
        } finally {
            ShardWorkers.overrideCount = null
        }
        assertArrayEquals(serial, MergedLinearRgb.toTriplets(rgba), 0f)
    }

    @Test fun mergedInputRequiresThreeSamplesAndFiniteData() {
        assertThrows(IllegalArgumentException::class.java) {
            MergedLinearRgb(2, 1, FloatArray(8))
        }
        assertThrows(IllegalArgumentException::class.java) {
            MergedLinearRgb(1, 1, floatArrayOf(0f, 0f, Float.NaN))
        }
    }

    // ---- provenance ----

    @Test fun provenanceEnforcesBurstArithmetic() {
        val base = provenance()
        assertThrows(IllegalArgumentException::class.java) {
            base.copy(rejectedFrames = 0)
        }
        assertThrows(IllegalArgumentException::class.java) {
            base.copy(acceptedFrames = 5)
        }
        assertThrows(IllegalArgumentException::class.java) {
            base.copy(sourceCameraId = " ")
        }
        assertThrows(IllegalArgumentException::class.java) {
            base.copy(outputScale = 0)
        }
    }

    @Test fun provenanceBlockCarriesEffectiveFrames() {
        val block = LinearRgbDngWriter.provenanceBlock(provenance())
        assertTrue(block.contains("- Effective frames: 1.0\n"))
        val merged = LinearRgbDngWriter.provenanceBlock(provenance().copy(effectiveFrames = 3.25))
        assertTrue(merged.contains("- Effective frames: 3.25\n"))
    }

    @Test fun provenanceRejectsSubUnityEffectiveFrames() {
        assertThrows(IllegalArgumentException::class.java) {
            provenance().copy(effectiveFrames = 0.5)
        }
        assertThrows(IllegalArgumentException::class.java) {
            provenance().copy(effectiveFrames = Double.NaN)
        }
    }

    @Test fun noiseProfileOverrideReplacesReferenceTag() {
        // metadata() carries a 6-coefficient reference profile; the override
        // must win byte-exactly, proving the merged model reaches the file.
        val override = doubleArrayOf(1e-5, 5e-8, 7.5e-6, 5e-8, 1.25e-5, 1e-7)
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.write(
                it, MergedLinearRgb(4, 2, FloatArray(4 * 2 * 3) { v -> v / 24f }),
                metadata(), provenance(), noiseProfileOverride = override)
        }.toByteArray()
        assertEquals(override.toList(), parse(bytes).doubles(51041))
    }

    @Test fun malformedOverrideFallsBackToReference() {
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.write(
                it, MergedLinearRgb(4, 2, FloatArray(4 * 2 * 3) { v -> v / 24f }),
                metadata(), provenance(), noiseProfileOverride = doubleArrayOf(1e-5, 5e-8, 7.5e-6))
        }.toByteArray()
        // Falls back to the metadata() reference profile (2.0e-5 S on red).
        assertEquals(2.0e-5, parse(bytes).doubles(51041)[0], 0.0)
    }

    @Test fun provenanceBlockCarriesEveryRequiredKey() {
        val block = LinearRgbDngWriter.provenanceBlock(provenance())
        assertTrue(block, block.startsWith("Captured with RawLens\nRAW burst merge (linear camera RGB)\n"))
        for (key in listOf(
            "\nPARAMETERS\n", "- Algorithm: ${LinearRgbDngWriter.ALGORITHM_VERSION}\n",
            "- Selected frames: 4\n", "- Accepted frames: 3\n",
            "- Rejected frames: 1\n", "- Reference timestamp: 123456789 ns\n",
            "- Output scale: 1x\n", "\nSource:\n", "- Camera: 0\n",
            "- Derivation: DerivedFromRawBurst\n", "- Lens shading applied: true\n",
            "- Effective frames: 1.0\n", "- Quantization: 4096 + x*61439 round-half-up, clipped to 0..65535 (BlackLevel 4096)\n"
        )) assertTrue("missing $key", block.contains(key))
    }

    @Test fun unknownTimestampIsNeverFabricated() {
        val block = LinearRgbDngWriter.provenanceBlock(
            provenance().copy(referenceTimestampNs = Long.MIN_VALUE)
        )
        assertTrue(block.contains("- Reference timestamp: ? ns"))
        assertFalse(block.contains("- Reference timestamp: 0 ns"))
    }

    // ---- file structure (parser-level) ----

    @Test fun writesLinearRawTagsAndNoCfaTags() {
        val parsed = parse(writeDefault())
        assertEquals(0x4949, parsed.u16(0))
        assertEquals(42, parsed.u16(2))
        assertEquals(8, parsed.u32(4))
        assertEquals(4, parsed.entry(256).value) // width
        assertEquals(2, parsed.entry(257).value) // height
        assertEquals(listOf(16, 16, 16), parsed.shorts(258))
        assertEquals(1, parsed.entry(259).value) // uncompressed
        assertEquals(34892, parsed.entry(262).value) // LinearRaw
        assertEquals(3, parsed.entry(277).value) // three samples
        assertEquals(1, parsed.entry(284).value) // chunky
        assertEquals(6, parsed.entry(274).value) // orientation echo
        assertEquals(2, parsed.entry(278).value) // single strip
        val stripOffset = parsed.entry(273).value
        val byteCount = parsed.entry(279).value
        assertEquals(4 * 2 * 3 * 2, byteCount)
        assertEquals(stripOffset + byteCount, parsed.bytes.size)
        // WhiteLevel count is SamplesPerPixel: one level per RGB channel.
        // A single value leaves LibRaw consumers with zero per-channel
        // whites, which crashes channel-normalizing readers.
        assertEquals(listOf(65535, 65535, 65535), parsed.longs(50717))
        assertEquals(listOf(1, 1), parsed.shorts(50713)) // 1x1 RGB tile: three black levels
        assertEquals(listOf(4096.0, 4096.0, 4096.0), parsed.rationals(50714)) // BlackLevel pedestal
        for (cfaTag in listOf(33421, 33422)) assertFalse("CFA tag $cfaTag", parsed.has(cfaTag))
    }

    @Test fun newSubfileTypeIsLong() {
        // TIFF 6.0 mandates LONG for tag 254; the native writer once emitted
        // SHORT, which Apple ImageIO (Finder Quick Look, sips) rejects while
        // darktable/exiftool stay lenient.
        val field = parse(writeDefault()).entry(254)
        assertEquals(4, field.type)
        assertEquals(1, field.count)
        assertEquals(0, field.value)
    }

    @Test fun pixelValuesRoundTripInRgbOrder() {
        // 4x2 field: gradient plus an over-white and a negative sample.
        val rgb = FloatArray(4 * 2 * 3) { i -> (i - 6) / 12f }
        rgb[0] = 1.5f; rgb[1] = -0.25f
        val parsed = parse(write(rgb, 4, 2))
        val stripOffset = parsed.entry(273).value
        for (i in rgb.indices) {
            val expected = LinearRgbDngWriter.quantize(rgb[i])
            val actual = parsed.u16(stripOffset + i * 2)
            assertEquals("sample $i", expected, actual)
        }
        // Chunky order: pixel (1,0) starts exactly one triplet past the origin.
        assertEquals(LinearRgbDngWriter.quantize(rgb[3]), parsed.u16(stripOffset + 3 * 2))
    }

    @Test fun colorMatricesAreWrittenInRowMajorOrder() {
        val parsed = parse(writeDefault())
        // Captured Camera2 column-major [1,4,7,-2,5,8,3,6,9] must land row-major.
        val expected = listOf(1.0, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
        assertEquals(expected, parsed.srationals(50721))
        assertEquals(listOf(0.9, 1.0, 1.1), parsed.rationals(50728)) // AsShotNeutral
        assertEquals(21, parsed.entry(50778).value)
        assertEquals(17, parsed.entry(50779).value)
    }

    @Test fun exposureIsoAndIdentityAreCopied() {
        val parsed = parse(writeDefault())
        val (num, den) = parsed.rational(33434)
        // Reduced rationals pin the value (10ms), not the numerator bytes.
        assertEquals(0.01, num.toDouble() / den, 1e-12)
        assertEquals(100, parsed.entry(34855).value)
        // OEM strings are environment-dependent ("unknown" under a JVM stub);
        // pin structure and the camera-ID suffix instead of exact values.
        assertTrue(parsed.ascii(271).isNotEmpty())
        assertTrue(parsed.ascii(272).isNotEmpty())
        assertTrue(parsed.ascii(50708).contains("(0)"))
        assertTrue(parsed.ascii(270).contains("- Derivation: DerivedFromRawBurst\n"))
    }

    @Test fun noiseProfileIsEmbeddedAsDoubles() {
        val parsed = parse(writeDefault())
        assertTrue("NoiseProfile", parsed.has(51041))
        assertEquals(
            listOf(2.0e-5, 1.0e-7, 1.5e-5, 1.0e-7, 2.5e-5, 2.0e-7),
            parsed.doubles(51041)
        )
    }

    @Test fun missingOptionalMetadataOmitsItsTags() {
        val metadata = mock(RawFrameMetadata::class.java)
        `when`(metadata.cameraId).thenReturn("0")
        `when`(metadata.exifOrientation).thenReturn(1)
        val image = MergedLinearRgb(2, 2, FloatArray(12) { 0.25f })
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.write(it, image, metadata, provenance())
        }.toByteArray()
        val parsed = parse(bytes)
        assertFalse(parsed.has(33434))
        assertFalse(parsed.has(34855))
        assertFalse(parsed.has(50779))
        assertFalse("NoiseProfile without a model", parsed.has(51041))
    }

    @Test fun provenanceCameraMustMatchReference() {
        val image = MergedLinearRgb(2, 2, FloatArray(12) { 0.25f })
        val metadata = mock(RawFrameMetadata::class.java)
        `when`(metadata.cameraId).thenReturn("1")
        `when`(metadata.exifOrientation).thenReturn(1)
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.write(it, image, metadata, provenance())
            }
        }
    }

    @Test fun captureTimeMillisLandsInExifDates() {
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.write(it, MergedLinearRgb(2, 2, FloatArray(12) { 0.25f }),
                metadata(), provenance(), captureTimeMillis = 1_700_000_000_123L)
        }.toByteArray()
        val exif = parse(bytes).subIfd(34665)
        val stamp = exif.ascii(36867)
        assertTrue(stamp, stamp.matches(Regex("\\d{4}:\\d\\d:\\d\\d \\d\\d:\\d\\d:\\d\\d")))
        assertEquals("123", exif.ascii(37520))
    }

    @Test fun nullCaptureTimeOmitsExifDatesButKeepsOpticalFacts() {
        val exif = parse(writeDefault()).subIfd(34665)
        assertFalse(exif.has(36867))
        assertTrue(exif.has(36864)) // ExifVersion still present
        assertTrue(exif.has(37377)) // shutter speed from the 10ms exposure
    }

    // ---- striped (memory-bounded) write ----

    @Test fun stripedWriteMatchesWholeWritePixelsAndTags() {
        // Gradient plus clippable samples; strip heights cover single-row,
        // exact-division, ragged-tail, and taller-than-frame bands. The
        // striped path bands the pixels into one TIFF strip per band (that
        // is what keeps a 12MP save off the heap), so the strip tables
        // (273/278/279) legitimately differ from the single-strip whole
        // write — every other tag and every sample byte must match.
        val w = 5; val h = 7
        val rgb = FloatArray(w * h * 3) { i -> (i - 9) / 31f }
        rgb[0] = 1.5f; rgb[1] = -0.25f
        val expected = ByteArrayOutputStream().also {
            LinearRgbDngWriter.write(it, MergedLinearRgb(w, h, rgb), metadata(), provenance())
        }.toByteArray()
        assertEquals(h, parse(expected).entry(278).value)
        for (stripRows in listOf(1, 2, 3, 7, 64)) {
            val actual = ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, w, h, metadata(), provenance(),
                    stripRows = stripRows) { startY, rows, band ->
                    rgb.copyInto(band, 0, startY * w * 3, (startY + rows) * w * 3)
                }
            }.toByteArray()
            assertSameImage("stripRows=$stripRows", expected, actual)
            // Taller-than-frame bands collapse to one strip of the frame.
            assertEquals(minOf(stripRows, h), parse(actual).entry(278).value)
        }
    }

    @Test fun stripedBandsCoverEveryRowExactlyOnceInOrder() {
        val seen = ArrayList<Pair<Int, Int>>()
        ByteArrayOutputStream().also {
            LinearRgbDngWriter.writeStriped(it, 4, 7, metadata(), provenance(),
                stripRows = 3) { startY, rows, band ->
                seen += startY to rows
                band.fill(0.25f, 0, 4 * rows * 3)
            }
        }
        assertEquals(listOf(0 to 3, 3 to 3, 6 to 1), seen)
    }

    @Test fun stripedWriteRejectsBadArguments() {
        val fill: (Int, Int, FloatArray) -> Unit = { _, _, _ -> }
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, 4, 2, metadata(), provenance(),
                    stripRows = 0, fillRgbStrip = fill)
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, 0, 2, metadata(), provenance(), fillRgbStrip = fill)
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, 4, 0, metadata(), provenance(), fillRgbStrip = fill)
            }
        }
        val mismatched = mock(RawFrameMetadata::class.java)
        `when`(mismatched.cameraId).thenReturn("1")
        `when`(mismatched.exifOrientation).thenReturn(1)
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, 4, 2, mismatched, provenance(), fillRgbStrip = fill)
            }
        }
    }

    @Test fun stripedWriteRejectsNonFiniteSamples() {
        assertThrows(IllegalArgumentException::class.java) {
            ByteArrayOutputStream().also {
                LinearRgbDngWriter.writeStriped(it, 2, 2, metadata(), provenance()) { _, rows, band ->
                    band.fill(0.25f, 0, 2 * rows * 3)
                    if (rows > 0) band[1] = Float.NaN
                }
            }
        }
    }

    // ---- helpers ----

    private fun provenance() = MergeProvenance(
        algorithmVersion = LinearRgbDngWriter.ALGORITHM_VERSION,
        selectedFrames = 4, acceptedFrames = 3, rejectedFrames = 1,
        referenceTimestampNs = 123456789L, outputScale = 1,
        sourceCameraId = "0", lensShadingApplied = true
    )

    private fun metadata(): RawFrameMetadata {
        val metadata = mock(RawFrameMetadata::class.java)
        `when`(metadata.cameraId).thenReturn("0")
        `when`(metadata.exifOrientation).thenReturn(6)
        `when`(metadata.referenceIlluminant1).thenReturn(21)
        `when`(metadata.referenceIlluminant2).thenReturn(17)
        `when`(metadata.neutralColorPoint).thenReturn(
            ImmutableDoubleValues(doubleArrayOf(0.9, 1.0, 1.1))
        )
        val captured = ImmutableDoubleValues(
            doubleArrayOf(1.0, 4.0, 7.0, -2.0, 5.0, 8.0, 3.0, 6.0, 9.0)
        )
        `when`(metadata.colorMatrix1).thenReturn(captured)
        `when`(metadata.colorMatrix2).thenReturn(captured)
        `when`(metadata.exposureTimeNanos).thenReturn(10_000_000L)
        `when`(metadata.sensitivityIso).thenReturn(100)
        `when`(metadata.cfaPattern).thenReturn(BayerPattern.RGGB)
        `when`(metadata.noiseProfile).thenReturn(
            ImmutableDoubleValues(doubleArrayOf(2.0e-5, 1.0e-7, 1.5e-5, 1.0e-7, 2.5e-5, 2.0e-7))
        )
        return metadata
    }

    private fun write(
        rgb: FloatArray = FloatArray(4 * 2 * 3) { it / 24f },
        w: Int = 4, h: Int = 2
    ): ByteArray = ByteArrayOutputStream().also {
        LinearRgbDngWriter.write(it, MergedLinearRgb(w, h, rgb), metadata(), provenance())
    }.toByteArray()

    private fun writeDefault(): ByteArray = write()

    private class Parsed(val bytes: ByteArray, val base: Int = 8) {
        private val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        data class Field(val type: Int, val count: Int, val value: Int)

        val entries: Map<Int, Field> = buildMap {
            val count = buffer.getShort(base).toInt() and 0xffff
            for (i in 0 until count) {
                val p = base + 2 + i * 12
                val tag = buffer.getShort(p).toInt() and 0xffff
                put(tag, Field(buffer.getShort(p + 2).toInt() and 0xffff, buffer.getInt(p + 4), buffer.getInt(p + 8)))
            }
        }

        /** Follows a sub-IFD pointer (EXIF 34665 / GPS 34853) to its directory. */
        fun subIfd(pointerTag: Int) = Parsed(bytes, entry(pointerTag).value)

        fun has(tag: Int) = entries.containsKey(tag)
        fun entry(tag: Int) = entries.getValue(tag)
        fun u16(offset: Int) = buffer.getShort(offset).toInt() and 0xffff
        fun u32(offset: Int) = buffer.getInt(offset)

        private fun payload(tag: Int): Int {
            val field = entry(tag)
            val unit = when (field.type) {
                3 -> 2; 4 -> 4; 5, 10, 12 -> 8; else -> 1
            }
            return if (field.count * unit <= 4) error("inline") else field.value
        }

        fun shorts(tag: Int): List<Int> {
            val field = entry(tag)
            assertEquals(3, field.type)
            return if (field.count * 2 <= 4) {
                List(field.count) { (field.value shr (it * 16)) and 0xffff }
            } else List(field.count) { u16(payload(tag) + it * 2) }
        }

        fun ascii(tag: Int): String {
            val field = entry(tag)
            assertEquals(2, field.type)
            // Short strings (SubSecTime "123\0") live inline in the value field.
            val bytes = if (field.count <= 4) {
                ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).apply {
                    putInt(field.value)
                }.array().copyOf(field.count)
            } else ByteArray(field.count) { buffer.get(field.value + it) }
            return bytes.toString(Charsets.US_ASCII).trimEnd('\u0000')
        }

        fun rationals(tag: Int): List<Double> {
            val field = entry(tag)
            assertEquals(5, field.type)
            return List(field.count) {
                val num = buffer.getInt(payload(tag) + it * 8)
                val den = buffer.getInt(payload(tag) + it * 8 + 4)
                num.toDouble() / den
            }
        }

        fun srationals(tag: Int): List<Double> {
            val field = entry(tag)
            assertEquals(10, field.type)
            return List(field.count) {
                val num = buffer.getInt(payload(tag) + it * 8)
                val den = buffer.getInt(payload(tag) + it * 8 + 4)
                num.toDouble() / den
            }
        }

        fun doubles(tag: Int): List<Double> {
            val field = entry(tag)
            assertEquals(12, field.type)
            return List(field.count) { buffer.getDouble(payload(tag) + it * 8) }
        }

        fun rational(tag: Int): Pair<Int, Int> {
            val field = entry(tag)
            assertEquals(5, field.type)
            assertEquals(1, field.count)
            return buffer.getInt(payload(tag)) to buffer.getInt(payload(tag) + 4)
        }

        fun longs(tag: Int): List<Int> {
            val field = entry(tag)
            assertEquals(4, field.type)
            return if (field.count * 4 <= 4) {
                List(field.count) { field.value }
            } else List(field.count) { buffer.getInt(field.value + it * 4) }
        }

        /** Raw value bytes of a tag (inline field or external payload). */
        fun rawBytes(tag: Int): ByteArray {
            val field = entry(tag)
            val unit = when (field.type) {
                3 -> 2; 4 -> 4; 5, 10, 12 -> 8; else -> 1
            }
            val size = field.count * unit
            return if (size <= 4) {
                ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).apply {
                    putInt(field.value)
                }.array().copyOf(size)
            } else bytes.copyOfRange(field.value, field.value + size)
        }

        /** Pixel bytes in strip order (all strips concatenated). */
        fun stripBytes(): ByteArray {
            val offsets = longs(273)
            val counts = longs(279)
            assertEquals(offsets.size, counts.size)
            val out = ByteArray(counts.sum())
            var o = 0
            for (i in offsets.indices) {
                bytes.copyInto(out, o, offsets[i], offsets[i] + counts[i])
                o += counts[i]
            }
            return out
        }
    }

    private fun parse(bytes: ByteArray) = Parsed(bytes)

    /**
     * Whole-write vs striped-write equivalence: identical tag sets, types,
     * counts, and payloads outside the strip tables, plus identical pixel
     * bytes in strip order.
     */
    private fun assertSameImage(message: String, a: ByteArray, b: ByteArray) {
        val pa = parse(a)
        val pb = parse(b)
        assertEquals("$message tags", pa.entries.keys, pb.entries.keys)
        for ((tag, fa) in pa.entries) {
            val fb = pb.entry(tag)
            assertEquals("$message tag $tag type", fa.type, fb.type)
            if (tag == 273 || tag == 279) continue // strip tables differ by construction
            assertEquals("$message tag $tag count", fa.count, fb.count)
            // RowsPerStrip and the sub-IFD pointers embed layout offsets
            // that legitimately move when the strip tables change size; the
            // sub-IFD contents are pinned separately (GpsDngWriterTest).
            if (tag == 278 || tag == 34665 || tag == 34853) continue
            assertArrayEquals("$message tag $tag payload", pa.rawBytes(tag), pb.rawBytes(tag))
        }
        assertArrayEquals("$message pixels", pa.stripBytes(), pb.stripBytes())
    }

    @Test
    fun hdrWhiteIsCappedSoFileNoiseSpansOneCode() {
        // Phone 2026-12-03 lamp bracket (-3/-6 EV): merge white 224.8, merged NoiseProfile O 4.69e-8
        // (read-noise variance at black, white = 1) -> the file keeps sigma >= 1 code: white ~13.3.
        val o = doubleArrayOf(4.69e-8, 4.0e-8, 4.7e-8)
        val w = LinearRgbDngWriter.fileWhite(224.8f, o)
        val expected = kotlin.math.sqrt(4.0e-8) * (65535 - 4096)
        assertEquals(expected, w.toDouble(), 1e-3)
        // A small white (highlight reconstruction) is kept; no noise model keeps the merge's white.
        assertEquals(2.96f, LinearRgbDngWriter.fileWhite(2.96f, o), 0f)
        assertEquals(224.8f, LinearRgbDngWriter.fileWhite(224.8f, null), 0f)
        assertEquals(1f, LinearRgbDngWriter.fileWhite(0.9f, o), 0f)
    }



    @Test
    fun hdrWhiteBeyondIntegerRangeWritesFloat32WithFullRange() {
        // Gradient over 20 stops (1e-4 .. 200 x the clip): an integer file would clip or posterize.
        val w = 64; val h = 8; val white = 200f
        val rgb = FloatArray(w * h * 3) { i -> (1e-4 * Math.pow(2e6, ((i / 3) % w) / (w - 1.0))).toFloat() }
        val override = doubleArrayOf(1e-5, 4e-12, 1e-5, 4e-12, 1e-5, 4e-12)   // sigma 2e-6 at black -> cap ~0.12
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.writeStriped(it, w, h, metadata(), provenance(), noiseProfileOverride = override,
                white = white, losslessJpeg = true, floatHdr = true) { startY, rows, band ->
                rgb.copyInto(band, 0, startY * w * 3, (startY + rows) * w * 3)
            }
        }.toByteArray()
                val d = parse(bytes)
        assertEquals(listOf(3, 3, 3), d.shorts(339))   // SampleFormat IEEE float
        assertEquals(1, d.entry(259).value)          // uncompressed (no lossless JPEG for float)
        assertEquals(listOf(32, 32, 32), d.shorts(258))
        val strip = ByteBuffer.wrap(d.stripBytes()).order(ByteOrder.LITTLE_ENDIAN)
        for (x in listOf(0, w / 2, w - 1)) {
            assertEquals(rgb[x * 3] * (1f / white), strip.getFloat(x * 12), 0f)   // writer scales by k = 1 / white
        }
    }

    @Test
    fun losslessJpegDirectoryIsAtTheFront() {
        // Stream readers (Android Skia RAW: 100 MB buffer) must find IFD0 without reading the tiles.
        val w = 64; val h = 48
        val rgb = FloatArray(w * h * 3) { (it % 97) / 97f }
        val file = java.io.File.createTempFile("ljpeg-front", ".dng").apply { deleteOnExit() }
        java.io.FileOutputStream(file).use {
            LinearRgbDngWriter.writeStriped(it, w, h, metadata(), provenance(), stripRows = 16,
                losslessJpeg = true, extraHead = 1000) { startY, rows, band ->
                rgb.copyInto(band, 0, startY * w * 3, (startY + rows) * w * 3)
            }
        }
        val bytes = file.readBytes()
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val ifd0 = b.getInt(4)
        val gapEnd = 8 + TinyDngImageWriter.DIRECTORY_GAP + 1000
        assertTrue("IFD0 at $ifd0", ifd0 in 8 until gapEnd)
        val d = Parsed(bytes, ifd0)
        assertEquals(7, d.entry(259).value)
        val tiles = d.entry(324)
        val first = if (tiles.count == 1) tiles.value else b.getInt(tiles.value)
        assertEquals(gapEnd, first)
    }

    /** Writes a 64x48 file, embeds a fake preview through [DngPreview.appendTo]; returns (before, after, new IFD0). */
    private fun previewRoundTrip(lossless: Boolean, extraHead: Int): Triple<ByteArray, ByteArray, Long> {
        val w = 64; val h = 48
        val rgb = FloatArray(w * h * 3) { (it % 89) / 89f }
        val file = java.io.File.createTempFile("preview-gap", ".dng").apply { deleteOnExit() }
        java.io.FileOutputStream(file).use {
            LinearRgbDngWriter.writeStriped(it, w, h, metadata(), provenance(), stripRows = 16,
                losslessJpeg = lossless, extraHead = extraHead) { startY, rows, band ->
                rgb.copyInto(band, 0, startY * w * 3, (startY + rows) * w * 3)
            }
        }
        val before = file.readBytes()
        val jpeg = ByteArray(3000) { (it * 7 + 1).toByte() }
        val ifd0 = java.io.RandomAccessFile(file, "rw").use { raf ->
            DngPreview.appendTo(raf.length(), { off, n -> ByteArray(n).also { raf.seek(off); raf.readFully(it) } },
                { off, bytes -> raf.seek(off); raf.write(bytes) }, jpeg, 32, 24)
        }
        return Triple(before, file.readBytes(), ifd0)
    }

    private fun firstDataOffset(bytes: ByteArray, ifd0: Int): Int {
        val d = Parsed(bytes, ifd0)
        val e = if (d.has(273)) d.entry(273) else d.entry(324)
        return if (e.count == 1) e.value else ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getInt(e.value)
    }

    @Test
    fun previewGoesIntoTheHeadGapOfBothLayouts() {
        // Uncompressed (header-first, S26 Ultra x3 40 MP) and lossless JPEG (x5 50 MP 2x): the new IFD0
        // and the preview must stay before the pixels, and no pixel byte may change.
        for (lossless in listOf(false, true)) {
            val (before, after, ifd0) = previewRoundTrip(lossless, DngPreview.tailBytes(3000))
            val first = firstDataOffset(after, ifd0.toInt())
            assertTrue("lossless=$lossless IFD0 $ifd0 >= data $first", ifd0 < first)
            assertEquals("lossless=$lossless file grew", before.size, after.size)
            assertArrayEquals(before.copyOfRange(first, before.size), after.copyOfRange(first, after.size))
            val d = Parsed(after, ifd0.toInt())
            assertEquals(6, d.entry(274).value)   // Orientation kept
            val preview = Parsed(after, d.entry(330).value)
            assertEquals(1, preview.entry(254).value)
            assertTrue(preview.entry(273).value + 3000 <= first)
        }
    }

    @Test
    fun previewWithoutGapIsAppended() {
        val (before, after, ifd0) = previewRoundTrip(false, 0)
        assertTrue(ifd0 >= before.size)
        assertArrayEquals(before.copyOfRange(8, before.size), after.copyOfRange(8, before.size))
    }

    @Test
    fun hdrWhiteDefaultsToIntegerCappedByNoise() {
        val w = 8; val h = 2
        val rgb = FloatArray(w * h * 3) { it * 10f }
        val override = doubleArrayOf(1e-5, 4e-8, 1e-5, 4e-8, 1e-5, 4e-8)   // sigma 2e-4 -> cap 12.29
        val bytes = ByteArrayOutputStream().also {
            LinearRgbDngWriter.writeStriped(it, w, h, metadata(), provenance(), noiseProfileOverride = override,
                white = 200f) { startY, rows, band -> rgb.copyInto(band, 0, startY * w * 3, (startY + rows) * w * 3) }
        }.toByteArray()
        val d = parse(bytes)
        assertEquals(listOf(1, 1, 1), d.shorts(339))
        val cap = kotlin.math.sqrt(4e-8) * (65535 - 4096)
        val strip = d.stripBytes()
        fun sample(i: Int) = (strip[2 * i].toInt() and 0xff) or ((strip[2 * i + 1].toInt() and 0xff) shl 8)
        assertEquals(LinearRgbDngWriter.quantize((10f / cap).toFloat()), sample(1))
    }
}
