// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test

/** Opt-in integration fixture; see tools/merge/hdrplus-auto/README.md. Uses the
 * production estimator, fallback meter and selector, not a Python reimplementation. */
class HdrPlusLocalBurstTest {
    @Test fun evaluateDecodedLocalBursts() {
        val path = System.getenv("RAWLENS_HDR_FIXTURES")
        assumeTrue("Set RAWLENS_HDR_FIXTURES to decoded fixtures", path != null)
        val root = File(path!!)
        val folders = root.listFiles()!!.filter { File(it, "frames.tsv").isFile }.sortedBy { it.name }
        assertTrue(folders.isNotEmpty())
        for (folder in folders) evaluate(folder)
    }

    private fun evaluate(folder: File) {
        val rows = File(folder, "frames.tsv").readLines().map { it.split('\t') }
        val width = rows[0][1].toInt()
        val height = rows[0][2].toInt()
        val frames = rows.indices.map { i -> ByteBuffer.wrap(File(folder, "$i.raw").readBytes()).order(ByteOrder.nativeOrder()) }
        val range = rows.map { it[3].toDouble() - it.drop(4).map(String::toDouble).average() }
        fun black(i: Int) = rows[i].drop(4).map(String::toFloat).toFloatArray()
        val start = System.nanoTime()
        val noise = RawSceneNoise.fit(frames.indices.map { i ->
            RawSceneNoise.sample(frames[i], width, height, black(i), rows[i][3].toFloat(), keepBelowBlack = true) },
            quantFloor = 1.0 / (12.0 * range[0] * range[0]), skipFlat = true)
        if (noise == null) {  // the app then merges at the default strength
            File(folder, "decision-fast.txt").writeText("noiseA=0.0\nnoiseB=0.0\n")
            println("${folder.name}: no noise model")
            return
        }
        val sigmas = frames.indices.map { i -> RawSceneNoise.frameSigma(frames[i], width, height, black(i), range[i], noise) }
        val cells = frames.indices.map { i -> RawSceneNoise.cellSigma(frames[i], width, height, black(i), range[i], noise)!! }
        val noiseMs = (System.nanoTime() - start) / 1e6
        val stats = frames.indices.map { i -> HdrPlusMotionMeter.frameStats(frames[i], width, height, normalizationRange = range[i]) }
        val deltas = (1 until frames.size).map { i -> HdrPlusMotionMeter.meanAbsDiffNormalized(frames[i-1], frames[i], width*height, normalizationRange = range[i]) }
        val hots = (1 until frames.size).map { i -> HdrPlusMotionMeter.blockHotFraction(frames[i-1], frames[i], width, height, normalizationRange = range[i]) }
        val ratios = (1 until frames.size).map { i -> HdrPlusMotionMeter.blockMismatchRatios(frames[i-1], frames[i], width, height, normalizationRange = range[i])!! }
        val dense = (0 until frames.size-1).map { i ->
            val buf = ByteBuffer.wrap(File(folder, "$i.mad").readBytes()).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer()
            DoubleArray(buf.remaining()).also { buf.get(it) }
        }
        val (mw, mh) = HdrPlusMotionMeter.mapCells(width, height)
        val m = HdrPlusMotionMeter.summarize(deltas, List(deltas.size) { 0L }, List(deltas.size) { 0L },
            List(deltas.size) { Double.NaN }, hots, stats.map { it.meanLevel }, stats.map { it.sharpness },
            ratios, mw, mh, dense, noiseModel = noise,
            codeRange = range[frames.size / 2], frameNoiseSigma = sigmas, frameNoiseSigmaCells = cells,
            spatialNoiseReference = RawSceneNoise.spatialNoiseReference(
                frames[frames.size / 2], width, height, range[frames.size / 2]))
        // Auto plan plus both forced paths, for side-by-side native merges.
        for ((name, quality) in listOf("decision" to null, "decision-hq" to true, "decision-fast" to false)) {
            val d = HdrPlusAutoSelect.select(m, frames.size, 0, quality, frames.size/2)
            val maps = d.strengthMaps!!
            val out = ByteBuffer.allocate(maps.sumOf { it.size } * 4).order(ByteOrder.LITTLE_ENDIAN)
            maps.forEach { map -> map.forEach { assertTrue(it.isFinite()); out.putFloat(it) } }
            File(folder, name.replace("decision", "strengths") + ".bin").writeBytes(out.array())
            File(folder, "$name.txt").writeText(listOf(
                "strength=${d.strength}", "hq=${d.highQuality}", "ref=${d.refIndex}",
                "kept=${d.keepIndices.joinToString(",")}", "frameStrengths=${d.frameStrengths!!.joinToString(",")}",
                "noiseA=${noise.a}", "noiseB=${noise.b}", "noiseBins=${noise.bins}", "noiseMs=$noiseMs",
                "mapMean=${maps.map { it.average() }.joinToString(",")}",
                "mapMin=${maps.minOf { it.minOrNull()!! }}", "mapMax=${maps.maxOf { it.maxOrNull()!! }}",
                "log=${d.logLine(frames.size)}").joinToString("\n"))
        }
        val d = HdrPlusAutoSelect.select(m, frames.size, 0, null, frames.size/2)
        println("${folder.name}: ${d.logLine(frames.size)} a=${noise.a} b=${noise.b} meterMs=$noiseMs")
    }
}
