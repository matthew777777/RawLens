// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.util.Log
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * The noise MFSRv2 measured in earlier photos, per camera mode and ISO, so that a merge need not measure it again (about 0.6 s on a
 * Mali-G615). Only the merge's own fits go in. One burst separates the two parts of the noise poorly, their mean over
 * several bursts is better than a fresh fit. The merge checks it against the burst's flat patches and measures anew when they disagree.
 */
internal object Mfsrv2Noise {
    /** One fit: variance = a * brightness + b for R, G, B; [ratio] = log(flat patches of single frames / fit). */
    data class Fit(val iso: Double, val a: List<Double>, val b: List<Double>, val ratio: Double)
    /** [uses]: merges since the last fit. */
    data class Store(val fits: List<Fit> = emptyList(), val uses: Int = 0)

    private const val MIN_FITS = 3
    private const val MAX_FITS = 12                 // per ISO window, the newest
    private const val MAX_TOTAL = 240
    private const val FIT_EVERY = 10                // photos: the store follows the camera
    /** Standard deviation of [Fit.ratio] over 21 bursts of 9 phones; few fits cannot show a smaller one. */
    private const val RATIO_SPREAD = 0.065
    private val WINDOW = ln(2.0) / 6                // a sixth of a stop each way

    private fun near(fit: Fit, iso: Double) = abs(ln(fit.iso / iso)) <= WINDOW

    /** MFSRV2_KNOWN_NOISE for [iso], or null: the merge has to measure. */
    fun known(store: Store, iso: Double): String? {
        val near = store.fits.filter { near(it, iso) }
        if (near.size < MIN_FITS || store.uses >= FIT_EVERY) return null
        // Within the window the photon part follows the ISO and the read part its square.
        fun mean(of: (Fit) -> Double) = near.sumOf(of) / near.size
        val a = List(3) { c -> mean { it.a[c] * iso / it.iso } }
        val b = List(3) { c -> mean { it.b[c] * (iso / it.iso) * (iso / it.iso) } }
        val ratio = mean { it.ratio }
        val spread = maxOf(sqrt(near.sumOf { (it.ratio - ratio) * (it.ratio - ratio) } / (near.size - 1)), RATIO_SPREAD)
        return (a + b + ratio + spread).joinToString(",") { String.format(Locale.ROOT, "%.6g", it) }
    }

    /** The store after a merge that reported [report] (nativeNoiseReport). */
    fun after(store: Store, iso: Double, report: String): Store {
        val word = report.split(' ')
        if (word[0] == "known") return store.copy(uses = store.uses + 1)
        val v = word.drop(1).map { it.toDoubleOrNull() ?: Double.NaN }
        if (word[0] != "fit" || v.size != 7 || v.any { !it.isFinite() } || v.take(6).any { it <= 0 }) return store
        val fits = store.fits + Fit(iso, v.subList(0, 3), v.subList(3, 6), v[6])
        val old = fits.filter { near(it, iso) }.dropLast(MAX_FITS).toSet()
        return Store(fits.filterNot { it in old }.takeLast(MAX_TOTAL), 0)
    }

    fun write(store: Store): String = buildString {
        append("mfsrv2-noise 1 ").append(store.uses).append('\n')
        store.fits.forEach { append((listOf(it.iso) + it.a + it.b + it.ratio).joinToString(" ")).append('\n') }
    }

    fun read(text: String): Store {
        val lines = text.lines()
        val head = lines[0].split(' ')
        if (head.size != 3 || head[0] != "mfsrv2-noise" || head[1] != "1") return Store()
        val fits = lines.drop(1).mapNotNull { line ->
            val v = line.split(' ').map { it.toDoubleOrNull() ?: Double.NaN }
            if (v.size != 8 || v.any { !it.isFinite() } || v.take(7).any { it <= 0 }) null else Fit(v[0], v.subList(1, 4), v.subList(4, 7), v[7])
        }
        return Store(fits, head[2].toIntOrNull() ?: 0)
    }

    /** The store of the camera mode a frame was taken with; null when the mode or its ISO is unknown. */
    class Entry private constructor(private val file: File, private val iso: Double) {
        fun known(): String? = known(load(), iso)
        fun after(report: String) {
            try {
                val part = File(file.path + ".part")
                part.writeText(write(after(load(), iso, report)))
                check(part.renameTo(file))
            } catch (failure: Exception) {
                Log.w("RawLensCamera", "mfsrv2: noise not kept", failure)
            }
        }
        private fun load(): Store = try { if (file.exists()) read(file.readText()) else Store() } catch (_: Exception) { Store() }

        companion object {
            fun of(context: Context, metadata: RawFrameMetadata, black: FloatArray, white: Float): Entry? {
                val source = RawNoiseModel.Source.of(metadata) ?: return null
                val mode = source.copy(rawModeKey = "${source.rawModeKey}|mfsrv2|${black.joinToString("/")}|$white")
                val path = RawNoiseModel.storePath(File(context.applicationContext.filesDir, "mfsrv2-noise"), mode) ?: return null
                return Entry(File(path), source.iso.toDouble())
            }
        }
    }
}
