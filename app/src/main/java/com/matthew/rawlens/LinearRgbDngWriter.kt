// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.os.Build
import java.io.OutputStream
import kotlin.math.roundToInt

/**
 * Merged linear camera RGB ready for prime-DNG serialization: three float
 * samples per pixel, already black-subtracted, normalized, and reference-
 * fallback-resolved by the burst merge. Alpha is not carried: use
 * [toTriplets] to drop it at the caller boundary.
 */
data class MergedLinearRgb(val width: Int, val height: Int, val rgb: FloatArray) {
    init {
        require(width > 0 && height > 0) { "Linear RGB frame must have positive dimensions" }
        require(rgb.size == Math.multiplyExact(Math.multiplyExact(width, height), 3)) {
            "Linear RGB must hold exactly three samples per pixel"
        }
        require(rgb.all(Float::isFinite)) { "Linear RGB DNG cannot contain NaN or infinity" }
    }

    companion object {
        fun toTriplets(rgba: FloatArray): FloatArray {
            require(rgba.size % 4 == 0) { "RGBA input must contain four floats per pixel" }
            // Sharded over the shared worker pool: shards cover disjoint
            // pixels with the serial index math untouched, so the repack is
            // bitwise-identical at any worker count (200MB pass at full res).
            val out = FloatArray(rgba.size / 4 * 3)
            ShardWorkers.forEachShard(rgba.size / 4) { p0, p1 ->
                for (p in p0 until p1) {
                    val o = p * 3
                    val r = p * 4
                    out[o] = rgba[r]
                    out[o + 1] = rgba[r + 1]
                    out[o + 2] = rgba[r + 2]
                }
            }
            return out
        }
    }
}

/**
 * Truthful merge provenance for the prime DNG ImageDescription block.
 * [rejectedFrames] must equal selected − accepted: silently dropped frames
 * are a lie about the burst, so the constructor enforces the arithmetic.
 */
data class MergeProvenance(
    val algorithmVersion: String,
    val selectedFrames: Int,
    val acceptedFrames: Int,
    val rejectedFrames: Int,
    /** Sensor-nanos timestamp of the reference frame; Long.MIN_VALUE when unknown (never fabricated). */
    val referenceTimestampNs: Long,
    /** Output scale relative to the sensor crop (1 = scale-1 native merge). */
    val outputScale: Int,
    val sourceCameraId: String,
    val lensShadingApplied: Boolean,
    /**
     * Measured effective merged frame count (mean support). 1.0 is the
     * unscaled reference profile. Recorded for audit; the NoiseProfile tag
     * itself carries the scaled pairs.
     */
    val effectiveFrames: Double = 1.0,
    val engineLabel: String = "RAW burst",
    val details: String = ""
) {
    init {
        require(algorithmVersion.isNotBlank()) { "Merge algorithm version must be recorded" }
        require(selectedFrames >= 1) { "Selected frame count must be at least 1" }
        require(acceptedFrames in 1..selectedFrames) {
            "Accepted frames must lie within 1..selectedFrames"
        }
        require(rejectedFrames == selectedFrames - acceptedFrames) {
            "Rejected frames must equal selected − accepted"
        }
        require(outputScale >= 1) { "Output scale must be at least 1" }
        require(sourceCameraId.isNotBlank()) { "Source camera ID must be recorded" }
        require(effectiveFrames.isFinite() && effectiveFrames >= 1.0) {
            "Effective frames must be a finite count of at least 1"
        }
    }
}

/**
 * Separate 16-bit Linear RGB (LinearRaw, PhotometricInterpretation
 * 34892) prime-DNG writer. Deliberately independent from [DngSaver] and the
 * source-Bayer writers: no CFA tags are emitted, and float camera RGB is
 * quantized only here, at the writer boundary.
 *
 * TIFF serialization is owned by the pinned TinyDNG writer
 * ([TinyDngImageWriter], striped writing): this object only assembles
 * the tag field lists (IFD layout, sorting, offsets, strip tables, and the
 * EXIF/GPS sub-IFDs are the native writer's job) and quantizes the pixels.
 * Geometry, compression, photometric, strip, and sample-format tags come from
 * TinyDNG itself and must never be passed as custom fields.
 *
 * Quantization policy (documented, parser-tested): sample 0 is stored at
 * [BLACK_PEDESTAL] (4096), sample 1 at white (65535), linear in between, and
 * the result is rounded half up to an unsigned 16-bit code. BlackLevel 4096
 * and WhiteLevel 65535 on all three channels describe that mapping exactly.
 * Negative samples (shadow noise that dips below zero) stay below the pedestal
 * instead of clipping to 0, so shadow averages are not lifted; values below
 * -[BLACK_PEDESTAL] / ([QUANTIZATION_SCALE] - [BLACK_PEDESTAL]) still clip, and
 * values above 1.0 (unclipped highlight energy) saturate at white. The cost is
 * 6.25 % of the code range (0.1 bit). The host tool (srp_dng) uses the same pedestal.
 *
 * Metadata policy: only reference-frame facts are copied (capture, exposure,
 * ISO, camera identity, white point, calibration, colour transforms,
 * orientation, sensor noise model). Lens shading is already in the RGB pixels
 * and its state travels in provenance. A geometric warp is not copied without
 * an explicit output-to-sensor mapping (merge output may be cropped/rescaled).
 * The NoiseProfile tag
 * carries the same DNG RGB S/O pairs as the source-Bayer path (via
 * [DngNoiseProfile]) so converters can apply profiled chroma denoise; it is
 * omitted — never fabricated — when the reference metadata carries no model.
 * BaselineNoise is deliberately unwritten: absent means 1.0, which is the
 * truthful value for un-denoised merge output.
 *
 * Merged bursts may pass [noiseProfileOverride]: post-merge S/O pairs
 * (reference profile scaled by the measured effective frame count).
 * Null keeps the reference profile exactly.
 */
object LinearRgbDngWriter {
    // PhotonCamera-parity linear merge version. Future SR hook: bump on SR return.
    const val ALGORITHM_VERSION = "RawLens-LinearMerge/4N-scale1-neutral-highlights"
    const val QUANTIZATION_SCALE = 65535.0
    /** DNG BlackLevel written for every merged linear file: sample 0 maps to this code. */
    const val BLACK_PEDESTAL = 4096
    const val DERIVATION = "DerivedFromRawBurst"
    /**
     * Default readback band height for [writeStriped]: 256 rows cost ~12MB
     * of float band plus ~17MB of GL scratch at 12MP, versus ~523MB of
     * transient direct + RGBA + triplet buffers for a whole-frame readback.
     */
    const val DEFAULT_STRIP_ROWS = 256

    /**
     * Whole-frame prime-DNG serialization as ONE strip (RowsPerStrip ==
     * height): pixel data quantizes straight into the single strip buffer.
     * Full-resolution callers that cannot hold the frame plus its strip
     * bytes must use [writeStriped] instead.
     */
    /**
     * @param captureTimeMillis wall-clock save time for the EXIF date tags
     *   (the savers' captureId); null omits all date tags.
     */
    fun write(
        output: OutputStream,
        image: MergedLinearRgb,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        gps: GpsLocation? = null,
        noiseProfileOverride: DoubleArray? = null,
        captureTimeMillis: Long? = null
    ) {
        val fields = headerFields(image.width, image.height, metadata, provenance,
            noiseProfileOverride, captureTimeMillis)
        val stripBytes = Math.multiplyExact(Math.multiplyExact(image.width * image.height, 3), 2)
        TinyDngImageWriter.write(output, image.width, image.height,
            samplesPerPixel = 3, bitsPerSample = 16, sampleFormat = 1,
            photometric = 34892, rowsPerStrip = image.height,
            fields = fields.fields, exif = fields.exif,
            gps = gps?.let { GpsTiffDirectory.fields(it) }, stripCount = 1) {
            quantizeStrip(image.rgb, 0, image.width * image.height, stripBytes)
        }
    }

    /**
     * Memory-bounded prime-DNG serialization for full-resolution merges.
     * Pixel-identical to [write]: the same tags and the same per-sample
     * quantization, but samples arrive band by band (one TIFF strip per
     * band of at most [stripRows] rows) instead of as one retained
     * [MergedLinearRgb] (~143MB at 12MP on top of the ~380MB a
     * whole-frame RGBA readback already holds — the combination OOMs a
     * 512MB-heap save). The strip tables are the only bytes that differ
     * from [write] in uncompressed mode. Lossless JPEG uses a seekable output
     * stream to finalize the TIFF directory after encoding the strips.
     *
     * [fillRgbStrip] must synchronously fill `rgb[0, width*rows*3)` with the
     * finite RGB triplets for rows `[startY, startY+rows)` in [MergedLinearRgb]
     * row order; bands run from `0` upward in steps of at most [stripRows].
     * Non-finite samples fail via [quantize], exactly as in [write].
     */
    fun writeStriped(
        output: OutputStream,
        width: Int,
        height: Int,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        gps: GpsLocation? = null,
        stripRows: Int = DEFAULT_STRIP_ROWS,
        noiseProfileOverride: DoubleArray? = null,
        captureTimeMillis: Long? = null,
        /**
         * Level of the sensor clip in the samples (LK-R HDR bracket / highlight reconstruction, > 1):
         * samples are written / [white] so the rebuilt highlights fit the 16-bit range, and
         * BaselineExposure = log2([white]) keeps the rendering's brightness. 1 = unchanged file.
         */
        white: Float = 1f,
        losslessJpeg: Boolean = false,
        /** Exposure-bracket merge: 32-bit float samples (full HDR range); an integer file otherwise. */
        floatHdr: Boolean = false,
        /** Free bytes kept after the directory at the front of the file (embedded preview, [DngPreview]). */
        extraHead: Int = 0,
        fillRgbStrip: (startY: Int, rows: Int, rgb: FloatArray) -> Unit
    ) {
        require(stripRows > 0) { "Strip height must be positive" }
        val fields = headerFields(width, height, metadata, provenance,
            noiseProfileOverride, captureTimeMillis, white, floatHdr)
        // LibRaw and dcraw wrap at the stored image width while decoding JPEG
        // rows. Include right-edge padding in the raster and crop via ActiveArea.
        // Lossless JPEG has no float mode: an HDR (float) file is written uncompressed.
        val ljpeg = losslessJpeg && !fields.float32
        val storedWidth = if (ljpeg) (width + 15) and -16 else width
        if (storedWidth != width) {
            fields.fields.longs(50829, 0, 0, height, width)
            fields.fields.longs(50719, 0, 0)
            fields.fields.longs(50720, width, height)
        }
        val stripCount = (height + stripRows - 1) / stripRows
        val band = FloatArray(Math.multiplyExact(Math.multiplyExact(width, stripRows), 3))
        TinyDngImageWriter.write(output, storedWidth, height,
            samplesPerPixel = 3, bitsPerSample = if (fields.float32) 32 else 16, sampleFormat = if (fields.float32) 3 else 1,
            photometric = 34892, rowsPerStrip = stripRows,
            fields = fields.fields, exif = fields.exif,
            gps = gps?.let { GpsTiffDirectory.fields(it) }, stripCount = stripCount,
            losslessJpeg = ljpeg,
            extraHead = (if (ljpeg) TinyDngImageWriter.DIRECTORY_GAP else 0) + extraHead) { strip ->
            val startY = strip * stripRows
            val rows = minOf(stripRows, height - startY)
            fillRgbStrip(startY, rows, band)
            if (fields.white > 1f) {
                val k = 1f / fields.white
                for (j in 0 until width * rows * 3) band[j] *= k
            }
            val rowBytes = Math.multiplyExact(storedWidth, if (fields.float32) 12 else 6)
            quantizeStrip(band, 0, width * rows, Math.multiplyExact(rowBytes, rows),
                rowSamples = width * 3, paddingBytes = (storedWidth - width) * 6, float32 = fields.float32)
        }
    }

    /** Tag field lists shared by [write] and [writeStriped]. */
    /** [white] = sample level of the sensor clip in the file; [float32] = 32-bit float samples (HDR). */
    private class HeaderFields(val fields: TiffFields, val exif: TiffFields?, val white: Float = 1f,
                               val float32: Boolean = false)

    /**
     * Sample level of the sensor clip actually written: [white] (the merge's HDR white), capped so
     * the file's own noise still spans at least one 16-bit code at black. Dividing by a large white
     * (a -6 EV bracket frame on a bulb gave 225) otherwise leaves the scene a few dozen codes above
     * the pedestal: posterized shadows, and a near-black picture in viewers that ignore
     * BaselineExposure. With noise sigma >= 1 code, quantization adds under 1/12 of the noise
     * variance. [offsets] = the unscaled NoiseProfile O terms (variance at black, white = 1);
     * none known keeps [white]. Only normal merges use this: an exposure-bracket merge ([writeStriped]
     * floatHdr) is written as 32-bit float linear RGB (SampleFormat 3, like darktable / HDRMerge
     * float output), BlackLevel 0, WhiteLevel 1, samples / white with BaselineExposure, nothing
     * clipped. Real-tag check 2026-12-03: LibRaw 0.22 and RawTherapee 5.13 render the float file like
     * the integer one; darktable opens it ~1.8 EV darker (own float defaults).
     */
    internal fun fileWhite(white: Float, offsets: DoubleArray?): Float {
        if (white <= 1f) return 1f
        val o = offsets?.filter { it.isFinite() && it > 0.0 }?.minOrNull() ?: return white
        val cap = kotlin.math.sqrt(o) * (QUANTIZATION_SCALE - BLACK_PEDESTAL)
        return minOf(white.toDouble(), maxOf(1.0, cap)).toFloat()
    }

    /**
     * Shared tags for [write] and [writeStriped]: identical fields for
     * identical dimensions and metadata, so the striped path cannot drift
     * from the parser-tested set. Structural tags (geometry, strips,
     * photometric, compression, sample format) are TinyDNG's and are never
     * listed here — passing one fails the native writer loudly.
     */
    private fun headerFields(
        width: Int,
        height: Int,
        metadata: RawFrameMetadata,
        provenance: MergeProvenance,
        noiseProfileOverride: DoubleArray?,
        captureTimeMillis: Long?,
        white: Float = 1f,
        floatHdr: Boolean = false
    ): HeaderFields {
        require(width > 0 && height > 0) { "Linear RGB frame must have positive dimensions" }
        require(metadata.cameraId == provenance.sourceCameraId) {
            "Provenance source camera must be the reference metadata camera"
        }
        require(metadata.exifOrientation in 1..8)
        val neutral = metadata.neutralColorPoint?.toDoubleArray()
            ?.takeIf { it.size >= 3 } ?: doubleArrayOf(1.0, 1.0, 1.0)
        val matrix = metadata.colorMatrix1?.let(::dngMatrix)
            ?.takeIf { it.size == 9 } ?: IDENTITY
        val cameraName = "${oem(Build.MANUFACTURER)} ${oem(Build.MODEL)} (${metadata.cameraId})"
        val fields = TiffFields().apply {
            ascii(270, provenanceBlock(provenance))
            ascii(271, oem(Build.MANUFACTURER))
            ascii(272, oem(Build.MODEL))
            shorts(274, metadata.exifOrientation)
            shorts(284, 1)
            ascii(305, "RawLens")
            bytes(50706, byteArrayOf(1, 4, 0, 0))
            bytes(50707, byteArrayOf(1, 4, 0, 0))
            ascii(50708, cameraName)
            ascii(50936, "RawLens Camera2 calibration")
            shorts(50713, 1, 1)
            srationals(50721, matrix)
            rationals(50728, neutral)
            shorts(50778, metadata.referenceIlluminant1 ?: 21)
        }
        // A non-positive exposure carries no information; omit rather than
        // write a zero-second tag. Same truthfulness rule as the ISO range.
        metadata.exposureTimeNanos?.takeIf { it > 0 }?.let {
            fields.rationals(33434, doubleArrayOf(it / 1e9))
        }
        metadata.sensitivityIso?.takeIf { it in 1..65535 }?.let {
            fields.shorts(34855, it)
        }
        // Preserve the full camera colour calibration. Omitting calibration/forward matrices
        // while retaining AsShotNeutral can change the rendering in external RAW developers.
        fun matrixTag(tag: Int, values: ImmutableDoubleValues?) {
            values?.let(::dngMatrix)?.let {
                require(it.size == 9 && it.all(Double::isFinite))
                fields.srationals(tag, it)
            }
        }
        matrixTag(50723, metadata.cameraCalibration1)
        matrixTag(50964, metadata.forwardMatrix1)
        if (metadata.colorMatrix2 != null && metadata.referenceIlluminant2 != null) {
            matrixTag(50722, metadata.colorMatrix2)
            matrixTag(50724, metadata.cameraCalibration2)
            matrixTag(50965, metadata.forwardMatrix2)
            fields.shorts(50779, metadata.referenceIlluminant2)
        }
        // Sensor noise model for profiled denoise downstream; same RGB S/O
        // pairs as the source-Bayer path. Omitted when the reference metadata
        // carries no model (cfaPattern is nullable, so no requireNotNull).
        // A merged-burst override (post-merge S/O scaled by effective frames)
        // takes precedence when it is a well-formed RGB profile; anything
        // else falls back to the reference model, never to fabrication.
        val mergedProfile = noiseProfileOverride
            ?.takeIf { it.size == 6 && it.all(Double::isFinite) }
        val profile = mergedProfile ?: metadata.cfaPattern?.let { pattern ->
            DngNoiseProfile.toRgb(metadata.noiseProfile?.toDoubleArray(), pattern,
                metadata.blackLevels?.toFloatArray(), metadata.whiteLevel)
        }
        val offsets = profile?.filterIndexed { i, _ -> i % 2 == 1 }?.toDoubleArray()
        val float32 = floatHdr
        val fw = if (float32) white else fileWhite(white, offsets)
        if (float32) {
            fields.rationals(50714, doubleArrayOf(0.0, 0.0, 0.0))
            fields.longs(50717, 1, 1, 1)
        } else {
            fields.rationals(50714, doubleArrayOf(BLACK_PEDESTAL.toDouble(), BLACK_PEDESTAL.toDouble(), BLACK_PEDESTAL.toDouble()))
            // One WhiteLevel per sample channel: the DNG spec fixes this
            // tag's count to SamplesPerPixel. A single value leaves
            // LibRaw-based readers with zero per-channel whites, which
            // crashes channel-normalizing consumers.
            fields.longs(50717, 65535, 65535, 65535)
        }
        if (fw > 1f) fields.srationals(50730, doubleArrayOf(kotlin.math.log2(fw.toDouble())))
        // Samples scaled by k = 1 / white: variance k^2 (S x + O) at x = x' / k -> S' = k S, O' = k^2 O.
        fun scaled(p: DoubleArray): DoubleArray {
            if (fw <= 1f) return p
            val k = 1.0 / fw
            return DoubleArray(p.size) { if (it % 2 == 0) p[it] * k else p[it] * k * k }
        }
        profile?.let { fields.doubles(51041, scaled(it)) }
        // The provenance timestamp is sensor-nanos (monotonic), not wall
        // clock: EXIF dates come only from the saver's wall-clock
        // captureTimeMillis, never from the sensor timebase.
        val exif = DngExifDirectory.fields(metadata, captureTimeMillis)
        return HeaderFields(fields, exif, fw, float32)
    }

    /**
     * Quantizes [pixels] triplets at [offset] into one little-endian strip
     * buffer of exactly [stripBytes]: the shared pixel loop for [write] and
     * [writeStriped], so both paths emit identical sample bytes.
     */
    private fun quantizeStrip(
        triplets: FloatArray, offset: Int, pixels: Int, stripBytes: Int,
        rowSamples: Int = pixels * 3, paddingBytes: Int = 0, float32: Boolean = false
    ): ByteArray {
        val bytes = ByteArray(stripBytes)
        // Sharded over samples: each sample quantizes independently into
        // disjoint byte pairs, so any worker count emits identical bytes.
        val samples = pixels * 3
        if (float32) {
            // 32-bit IEEE float, little endian, no padding (float files are never lossless JPEG).
            ShardWorkers.forEachShard(samples) { p0, p1 ->
                for (p in p0 until p1) {
                    val v = triplets[offset + p]
                    require(v.isFinite()) { "Linear RGB DNG cannot contain NaN or infinity" }
                    val b = java.lang.Float.floatToRawIntBits(v)
                    val o = p * 4
                    bytes[o] = b.toByte(); bytes[o + 1] = (b shr 8).toByte()
                    bytes[o + 2] = (b shr 16).toByte(); bytes[o + 3] = (b shr 24).toByte()
                }
            }
            return bytes
        }
        ShardWorkers.forEachShard(samples) { p0, p1 ->
            var o = p0 * 2 + (p0 / rowSamples) * paddingBytes
            var nextRow = (p0 / rowSamples + 1) * rowSamples
            for (p in p0 until p1) {
                if (p == nextRow) {
                    o += paddingBytes
                    nextRow += rowSamples
                }
                val q = quantize(triplets[offset + p])
                bytes[o] = q.toByte()
                bytes[o + 1] = (q shr 8).toByte()
                o += 2
            }
        }
        return bytes
    }

    /**
     * Documented quantization: code = BLACK_PEDESTAL + sample x (65535 - BLACK_PEDESTAL),
     * rounded half up, clipped to [0, 65535]. Negative samples keep their place
     * below the pedestal. Visible for parser tests; the writer boundary is its only caller
     * (and [HdrPlusDngWriter], which must share this mapping).
     */
    fun quantize(sample: Float): Int {
        require(sample.isFinite()) { "Linear RGB DNG cannot contain NaN or infinity" }
        val span = QUANTIZATION_SCALE - BLACK_PEDESTAL
        return (BLACK_PEDESTAL + sample.toDouble() * span).roundToInt()
            .coerceIn(0, 65535)
    }

    /**
     * Human-readable multi-line provenance record for ImageDescription, in
     * the sectioned style of upstream multiframe descriptions. Deterministic
     * for a fixed input; unknown reference timestamps serialize as `?`,
     * never as a fabricated zero. Visible for parser tests.
     */
    fun provenanceBlock(provenance: MergeProvenance): String {
        val timestamp = if (provenance.referenceTimestampNs == Long.MIN_VALUE) "?"
            else provenance.referenceTimestampNs.toString()
        return "Captured with RawLens\n" +
            "${provenance.engineLabel} merge (linear camera RGB)\n" +
            "\nPARAMETERS\n" +
            "- Algorithm: ${provenance.algorithmVersion}\n" +
            "- Selected frames: ${provenance.selectedFrames}\n" +
            "- Accepted frames: ${provenance.acceptedFrames}\n" +
            "- Rejected frames: ${provenance.rejectedFrames}\n" +
            "- Output scale: ${provenance.outputScale}x\n" +
            "- Lens shading applied: ${provenance.lensShadingApplied}\n" +
            "- Effective frames: ${formatEffectiveFrames(provenance.effectiveFrames)}\n" +
            provenance.details +
            "\nSource:\n" +
            "- Camera: ${provenance.sourceCameraId}\n" +
            "- Reference timestamp: $timestamp ns\n" +
            "- Derivation: $DERIVATION\n" +
            "- Quantization: $BLACK_PEDESTAL + x*${65535 - BLACK_PEDESTAL} round-half-up, clipped to 0..65535 (BlackLevel $BLACK_PEDESTAL)\n"
    }

    /**
     * Locale-free 4-decimal rendering of the effective frame count for
     * provenance records. Visible so parser tests pin the exact bytes.
     */
    fun formatEffectiveFrames(n: Double): String {
        require(n.isFinite() && n >= 1.0) { "Effective frames must be a finite count of at least 1" }
        return (kotlin.math.round(n * 1e4) / 1e4).toString()
    }

    // Match TinyDngMetadata's RAW_SENSOR serialization. Camera2 snapshots are column-major
    // because getElement takes (column, row); TIFF/DNG matrix tags must be row-major.
    private fun dngMatrix(values: ImmutableDoubleValues): DoubleArray {
        require(values.size == 9)
        return DoubleArray(9) { values[(it % 3) * 3 + it / 3] }
    }

    // OEM strings are never null on device, but a JVM-stubbed Build field is:
    // record "unknown" rather than crashing the save or fabricating identity.
    private fun oem(value: String?) = value ?: "unknown"

    private val IDENTITY = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
}
