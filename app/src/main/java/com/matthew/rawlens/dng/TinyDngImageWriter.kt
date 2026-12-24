// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/**
 * Kotlin facade for the pinned TinyDNG writer (`rawLensDng` native library,
 * header-first streaming mode): the header, IFD, extras and sub-IFDs go out
 * at [open] with precomputed offsets, then quantized little-endian strips
 * append in index order, and [close] verifies completeness. Works with any
 * [OutputStream] (files, MediaStore, in-memory) — the sink never seeks.
 *
 * Loading order: explicit `-Drawlens.dnglib=<path>` override (unit tests),
 * then `System.loadLibrary` (Android packaging, developers with the lib on
 * `java.library.path`), then classpath extraction of the Gradle-staged
 * per-platform binary (desktop).
 */
object TinyDngImageWriter {
    const val TAG_EXIF_IFD_POINTER = 34665
    const val TAG_GPS_IFD_POINTER = 34853

    @Volatile private var loaded = false

    @Synchronized
    fun load() {
        if (loaded) return
        System.getProperty("rawlens.dnglib")?.let { path ->
            System.load(path)
            loaded = true
            return
        }
        runCatching {
            System.loadLibrary("rawLensDng")
            loaded = true
            return
        }
        val (dir, file) = platformResource()
            ?: throw UnsatisfiedLinkError(
                "rawLensDng: unsupported platform ${System.getProperty("os.name")}" +
                    "/${System.getProperty("os.arch")} (need Linux/macOS/Android)"
            )
        val resource = "/native/$dir/$file"
        val stream = TinyDngImageWriter::class.java.getResourceAsStream(resource)
            ?: throw UnsatisfiedLinkError(
                "rawLensDng: $resource missing from the classpath " +
                    "(build it with :app:buildDngNativeHost, or pass -Drawlens.dnglib=<path>)"
            )
        val tmp = File.createTempFile("librawLensDng-", "-$file").apply { deleteOnExit() }
        stream.use { input -> tmp.outputStream().use { input.copyTo(it) } }
        tmp.setReadable(true, true)
        tmp.setExecutable(true, true)
        tmp.setWritable(false, false)   // Android 17 safer native loading: read-only libraries only
        System.load(tmp.absolutePath)
        loaded = true
    }

    /** Pair of (resource dir, file name) for this OS/arch, or null. */
    private fun platformResource(): Pair<String, String>? {
        val os = System.getProperty("os.name").orEmpty().lowercase()
        val arch = System.getProperty("os.arch").orEmpty().lowercase()
        val dir = when {
            "mac" in os && ("aarch64" in arch || "arm64" in arch) -> "macos-arm64"
            "mac" in os && "x86_64" in arch -> "macos-x64"
            "linux" in os && "aarch64" in arch -> "linux-arm64"
            "linux" in os && ("amd64" in arch || "x86_64" in arch) -> "linux-x64"
            else -> return null
        }
        val ext = if ("mac" in os) "dylib" else "so"
        return dir to "librawLensDng.$ext"
    }

    /**
     * Opens a writer and returns its native handle. Uncompressed output
     * writes the directory first. Lossless JPEG uses one tile per band and
     * finalizes the directory via the file channel. The stored image width
     * and compressed band height must be multiples of 16.
     * [fields] must not duplicate tinydng-generated tags (geometry, strips,
     * photometric, compression); sub-IFD lists may be null/empty to omit.
     */
    fun open(
        output: OutputStream,
        width: Int,
        height: Int,
        samplesPerPixel: Int,
        bitsPerSample: Int,
        sampleFormat: Int,
        photometric: Int,
        rowsPerStrip: Int,
        fields: TiffFields,
        exif: TiffFields?,
        gps: TiffFields?,
        losslessJpeg: Boolean = false,
        /**
         * Free zero bytes kept before the pixel data (TinyDNG reserve_head): room for the directory of a lossless
         * file ([DIRECTORY_GAP]) and an embedded preview. 0 (default) = the old layout, byte for byte.
         */
        extraHead: Int = 0
    ): Long {
        val channel = if (losslessJpeg) {
            require(output is FileOutputStream) { "Lossless JPEG DNG requires a seekable file stream" }
            output.channel
        } else null
        load()
        return nativeOpen(width, height, samplesPerPixel, bitsPerSample,
            sampleFormat, photometric, rowsPerStrip,
            fields.descriptors.toIntArray(), fields.payloads.toTypedArray(),
            exif?.takeUnless { it.isEmpty }?.descriptors?.toIntArray(),
            exif?.takeUnless { it.isEmpty }?.payloads?.toTypedArray(),
            gps?.takeUnless { it.isEmpty }?.descriptors?.toIntArray(),
            gps?.takeUnless { it.isEmpty }?.payloads?.toTypedArray(),
            output, channel, extraHead)
    }

    /**
     * Lossless JPEG files are finalized after the tiles; without a gap their directory lands at the end of the
     * file, where readers that buffer only the start of a stream never see it (Android Skia RAW codec: 100 MB;
     * S26 Ultra 2026-12-09: 180 MB 2x LK-R DNGs shown sideways and slowly in the gallery). The directory
     * (a few KB) goes into this gap after the header instead; it falls back to the end if it does not fit.
     * Opt-in ([open] extraHead): only the merged Linear DNG writer uses it (files past 100 MB). Single-frame
     * CFA DNGs keep the old layout (OnePlus 13 Photon / Quad Res 50 MP saves turned unreadable with the gap
     * on every lossless file, 2026-12-09; cause not reproduced on the Mac).
     */
    const val DIRECTORY_GAP = 64 * 1024

    /** Appends one band (`width*rows*samples*bits/8` bytes, LE). */
    fun append(handle: Long, stripIndex: Int, strip: ByteArray) {
        nativeAppend(handle, stripIndex, strip)
    }

    /**
     * One-shot lossless-JXL write for merged 16-bit CFA mosaics (DNG 1.7,
     * Compression 52546). [mosaic] is the full-frame little-endian u16
     * raster. TinyDNG handles lossless encoding and supplies missing DNG 1.7
     * version tags. EXIF/GPS sub-IFDs ride along, so merged
     * JXL files keep location. Uncompressed merges keep using [write].
     */
    fun writeCompressed(
        output: OutputStream,
        width: Int,
        height: Int,
        mosaic: ByteArray,
        fields: TiffFields,
        exif: TiffFields?,
        gps: TiffFields?
    ) {
        load()
        nativeWriteCompressed(mosaic, width, height,
            fields.descriptors.toIntArray(), fields.payloads.toTypedArray(),
            exif?.takeUnless { it.isEmpty }?.descriptors?.toIntArray(),
            exif?.takeUnless { it.isEmpty }?.payloads?.toTypedArray(),
            gps?.takeUnless { it.isEmpty }?.descriptors?.toIntArray(),
            gps?.takeUnless { it.isEmpty }?.payloads?.toTypedArray(),
            output)
    }

    /**
     * Writes the existing little-endian CFA codes as lossless JPEG tiles.
     * The caller supplies the original active area and crop tags so readers
     * exclude the right-edge padding without shifting the CFA pattern.
     */
    internal fun writeLosslessCfa(
        output: OutputStream,
        width: Int,
        height: Int,
        mosaic: ByteBuffer,
        fields: TiffFields,
        exif: TiffFields? = null,
        gps: TiffFields? = null
    ) {
        require(width in 1..65520 && height in 1..65535)
        val storedWidth = (width + 15) and -16
        val rowBytes = width * 2
        val storedRowBytes = storedWidth * 2
        val rowsPerTile = 256
        val source = mosaic.duplicate()
        require(source.remaining().toLong() == rowBytes.toLong() * height)
        write(output, storedWidth, height, 1, 16, 1, 32803, rowsPerTile,
            fields, exif, gps, (height + rowsPerTile - 1) / rowsPerTile, losslessJpeg = true) { tile ->
            val rows = minOf(rowsPerTile, height - tile * rowsPerTile)
            ByteArray(storedRowBytes * rows).also { band ->
                if (width == storedWidth) source.get(band)
                else repeat(rows) { row -> source.get(band, row * storedRowBytes, rowBytes) }
            }
        }
    }

    /** Verifies every strip arrived and releases the native handle. */
    fun close(handle: Long) {
        nativeClose(handle)
    }

    /**
     * One-shot write for callers holding all pixels: opens with
     * [rowsPerStrip], appends each band via [fillStrip], closes. [fillStrip]
     * must synchronously fill exactly one strip's bytes for [stripIndex].
     */
    fun write(
        output: OutputStream,
        width: Int,
        height: Int,
        samplesPerPixel: Int,
        bitsPerSample: Int,
        sampleFormat: Int,
        photometric: Int,
        rowsPerStrip: Int,
        fields: TiffFields,
        exif: TiffFields?,
        gps: TiffFields?,
        stripCount: Int,
        losslessJpeg: Boolean = false,
        extraHead: Int = 0,
        fillStrip: (stripIndex: Int) -> ByteArray
    ) {
        val handle = open(output, width, height, samplesPerPixel, bitsPerSample,
            sampleFormat, photometric, rowsPerStrip, fields, exif, gps, losslessJpeg, extraHead)
        // A failing fill (e.g. non-finite samples rejected by the caller's
        // quantizer) must surface its own exception: the close of an
        // incomplete image would otherwise mask it with an IOException.
        // The handle is still released; its error is then irrelevant.
        var complete = false
        try {
            for (strip in 0 until stripCount) append(handle, strip, fillStrip(strip))
            complete = true
        } finally {
            if (complete) close(handle) else runCatching { close(handle) }
        }
    }

    private external fun nativeOpen(
        width: Int, height: Int, samplesPerPixel: Int, bitsPerSample: Int,
        sampleFormat: Int, photometric: Int, rowsPerStrip: Int,
        descriptors: IntArray, payloads: Array<ByteArray>,
        exifDescriptors: IntArray?, exifPayloads: Array<ByteArray>?,
        gpsDescriptors: IntArray?, gpsPayloads: Array<ByteArray>?,
        output: OutputStream, channel: FileChannel?, reserveHead: Int
    ): Long

    private external fun nativeAppend(handle: Long, stripIndex: Int, strip: ByteArray)
    private external fun nativeClose(handle: Long)

    private external fun nativeWriteCompressed(
        mosaic: ByteArray, width: Int, height: Int,
        descriptors: IntArray, payloads: Array<ByteArray>,
        exifDescriptors: IntArray?, exifPayloads: Array<ByteArray>?,
        gpsDescriptors: IntArray?, gpsPayloads: Array<ByteArray>?,
        output: OutputStream
    )
}
