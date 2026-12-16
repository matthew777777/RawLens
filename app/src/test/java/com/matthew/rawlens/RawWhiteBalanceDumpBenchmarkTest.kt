// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs [RawWhiteBalanceFallback] over mosaics dumped by tools/models/awb-net/dump_raw.py
 * (env WB_DUMP_DIR with manifest.tsv) and writes the camera-space neutral per
 * file to WB_DUMP_DIR/fallback.tsv; tools/models/awb-net/compare.py scores it against
 * the darktable labels next to the AWB network. Skipped without the env var.
 */
class RawWhiteBalanceDumpBenchmarkTest {
    private fun d(s: String) = ImmutableDoubleValues(s.split(',').map { it.trim().toDouble() }.toDoubleArray())

    @Test fun dumpedMosaics() {
        val dir = System.getenv("WB_DUMP_DIR")?.let(::File)
        assumeTrue(dir != null && File(dir, "manifest.tsv").exists())
        val out = StringBuilder()
        val limit = System.getenv("WB_DUMP_LIMIT")?.toIntOrNull() ?: Int.MAX_VALUE
        File(dir, "manifest.tsv").readLines().take(limit).forEach { line ->
            val f = line.split('\t')
            val w = f[2].toInt()
            val h = f[3].toInt()
            val black = f[5].split(',').map { it.toFloat() }.toFloatArray()
            val locus = RawWhiteBalanceFallback.Locus.from(d(f[7]), d(f[8]), d(f[9]), d(f[10]), f[11].toInt(), f[12].toInt())
            val ev = f[13].toDoubleOrNull()?.takeIf { it.isFinite() }
            val bytes = File(dir, f[1]).readBytes()
            val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
            buf.rewind()
            val started = System.nanoTime()
            val e = RawWhiteBalanceFallback.estimateDetailed(buf, w * 2, 2, w, h, f[4].toInt(), black, f[6].toFloat(), locus, ev)
            val ms = (System.nanoTime() - started) / 1e6
            val gw = RawWhiteBalanceFallback.estimateDetailed(buf, w * 2, 2, w, h, f[4].toInt(), black, f[6].toFloat(), null, null)
            out.append(f[0]).append('\t')
                .append(e?.neutral?.joinToString(",") ?: "nan,nan,nan").append('\t')
                .append(e?.confidence ?: Double.NaN).append('\t').append("%.1f".format(ms)).append('\t')
                .append(gw?.neutral?.joinToString(",") ?: "nan,nan,nan").append('\n')
        }
        File(dir, "fallback.tsv").writeText(out.toString())
    }
}
