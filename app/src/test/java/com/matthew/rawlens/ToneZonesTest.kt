// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.pow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ToneZonesTest {
    private val steps = floatArrayOf(-1f, 0f, 1f)
    private val mappers = PhotoToneMapper.entries
    private fun start(m: PhotoToneMapper) = JpegOutputSettings(toneMapper = m)

    /** Display code (0..255) of a neutral patch [stops] from middle grey. */
    private fun code(s: JpegOutputSettings, stops: Double): Float {
        val x = (.18 * 2.0.pow(stops)).toFloat()
        val e = VfToneLut.encode(floatArrayOf(x, x, x), s)
        return (e[0] + e[1] + e[2]) / 3f * 255f
    }

    @Test fun neutralControlsChangeNothing() {
        val rgb = floatArrayOf(.03f, .4f, 2f)
        for (m in mappers) {
            val s = start(m)
            assertEquals(s, ToneControl.reset(s))
            for (c in ToneControl.entries) assertEquals("$m $c", 0f, c.read(s), 1e-6f)
            assertTrue(VfToneLut.encode(rgb, s).contentEquals(VfToneLut.encode(rgb, ToneControl.reset(s))))
        }
    }

    @Test fun controlsReadBackAndSurviveSaving() {
        for (m in mappers) for (c in ToneControl.entries) for (v in floatArrayOf(-1f, -.4f, .3f, 1f)) {
            val s = c.write(start(m), v).resolvedForPlatform()
            assertEquals("$m $c", v, c.read(s), 1e-4f)
            for (o in ToneControl.entries) if (o != c) assertEquals("$m $c moved $o", 0f, o.read(s), 1e-5f)
        }
    }

    @Test fun eachMapperKeepsItsOwnValues() {
        for (m in mappers) {
            val edited = ToneControl.entries.fold(start(m)) { s, c -> c.write(s, .5f) }
            for (other in mappers) if (other != m) for (c in ToneControl.entries)
                assertEquals("$m leaked $c into $other", 0f, c.read(edited.copy(toneMapper = other)), 0f)
        }
    }

    @Test fun rangesMoveTheirOwnTonesInEveryMapper() {
        for (m in mappers) {
            val s = start(m)
            fun change(c: ToneControl, v: Float, stops: Double) = code(c.write(s, v), stops) - code(s, stops)
            for (c in ToneControl.entries) println("OWN $m $c: " + floatArrayOf(-1f, 1f).joinToString(" | ") { v ->
                listOf(-6.0, -4.0, -2.0, 0.0, 1.0, 2.0, 3.0).joinToString(" ") { "%+.0f".format(change(c, v, it)) } })
            for (v in floatArrayOf(-1f, 1f)) {
                val low = v * change(ToneControl.SHADOWS, v, -3.0); val lowGrey = abs(change(ToneControl.SHADOWS, v, 0.0))
                assertTrue("$m shadows $v: $low at -3, $lowGrey at grey", low > 8f && lowGrey < low / 3)
                val mid = v * change(ToneControl.MIDTONES, v, 0.0)
                assertTrue("$m midtones $v: $mid", mid > 15f)
                val high = v * change(ToneControl.HIGHLIGHTS, v, 2.0); val highGrey = abs(change(ToneControl.HIGHLIGHTS, v, 0.0))
                assertTrue("$m highlights $v: $high at +2, $highGrey at grey", high > 5f && highGrey < high / 3)
                val slope = change(ToneControl.CONTRAST, v, 1.0) - change(ToneControl.CONTRAST, v, -2.0)
                assertTrue("$m contrast $v: $slope", v * slope > 8f)
            }
        }
    }

    @Test fun colourControlsPurityInEveryMapper() {
        fun purity(s: JpegOutputSettings): Float {
            val e = VfToneLut.encode(floatArrayOf(.30f, .18f, .12f), s); return (e.max() - e.min()) * 255f
        }
        for (m in mappers) {
            val s = start(m)
            val (none, base, full) = listOf(-1f, 0f, 1f).map { purity(ToneControl.COLOUR.write(s, it)) }
            println("COLOUR $m: %.0f %.0f %.0f".format(none, base, full))
            assertTrue("$m $none $base $full", none < 6f && full > base * 1.15f)
        }
    }

    @Test fun tonesNeverSwapOrderForAnyCombination() {
        val looks = mappers.filter { it != PhotoToneMapper.OPENDRT }.map(::start) + OpenDrt.LOOKS.indices.map {
            start(PhotoToneMapper.OPENDRT).copy(toneLook = ToneLookSettings(openDrt = OpenDrtSettings().withLook(it))) }
        for (s in looks) for (sh in steps) for (mi in steps) for (hi in steps) for (co in steps) {
            val e = listOf(ToneControl.SHADOWS to sh, ToneControl.MIDTONES to mi, ToneControl.HIGHLIGHTS to hi, ToneControl.CONTRAST to co)
                .fold(s) { a, (c, v) -> c.write(a, v) }
            val p = AgxDisplayTransform.Prepared(e)
            var previous = 0f
            for (i in 0..240) {
                val y = AgxDisplayTransform.scopeCurve((.18 * 2.0.pow(-10.0 + 16.0 * i / 240)).toFloat(), p) * 255f
                assertTrue("${s.toneMapper} look ${s.toneLook.openDrt.look} fold at step $i ($sh $mi $hi $co): $previous -> $y", y.isFinite() && y >= previous - .35f)
                previous = maxOf(previous, y)
            }
        }
    }

    @Test fun scopesFollowTheSameCurve() {
        for (m in mappers) {
            val s = ToneControl.HIGHLIGHTS.write(ToneControl.MIDTONES.write(ToneControl.SHADOWS.write(start(m), .7f), -.4f), -.6f)
            for (stops in listOf(-4.0, -1.0, 0.0, 2.0)) assertEquals("$m $stops", code(s, stops),
                AgxDisplayTransform.scopeCurve((.18 * 2.0.pow(stops)).toFloat(), s) * 255f, 1.5f)
        }
    }

    @Test fun displayLumaPicksTheRangeTheEyeSees() {
        assertEquals(ToneZone.SHADOWS, ToneZone.ofDisplayLuma(.1f))
        assertEquals(ToneZone.MIDTONES, ToneZone.ofDisplayLuma(.46f))
        assertEquals(ToneZone.HIGHLIGHTS, ToneZone.ofDisplayLuma(.9f))
    }

    @Test fun viewfinderLutsMatchTheSavedPipeline() {
        val rnd = java.util.Random(3)
        val samples = List(3000) {
            val y = 2.0.pow(-10.0 + 13.0 * rnd.nextDouble()).toFloat()
            val sat = rnd.nextFloat() * .5f
            FloatArray(3) { y * (1f - sat + sat * 2f * rnd.nextFloat()) }
        }
        for (m in mappers) for (v in listOf(FloatArray(6), floatArrayOf(0f, 0f, -1f, 1f, 1f, 1f), floatArrayOf(1f, 1f, 1f, -1f, -1f, -1f))) {
            val s = ToneControl.entries.foldIndexed(start(m)) { i, a, c -> c.write(a, v[i]) }
            fun p99(lut: FloatArray) = samples.map { a ->
                val d = VfToneLut.encode(a, s); val l = VfToneLut.lookup(lut, a)
                (0..2).maxOf { abs(d[it] - l[it]) } * 255f
            }.sorted().let { it[(it.size * .99).toInt()] }
            VfToneLut.draft(s)
            val t0 = System.nanoTime(); val draft = VfToneLut.draft(s); val t1 = System.nanoTime(); val full = VfToneLut.bake(s); val t2 = System.nanoTime()
            val d = p99(draft); val f = p99(full)
            println("VF $m ${v.toList()}: draft p99 %.2f (%.0f ms), full p99 %.2f (%.0f ms)".format(d, (t1 - t0) / 1e6, f, (t2 - t1) / 1e6))
            assertTrue("$m full $f", f < 6f); assertTrue("$m draft $d", d < 12f)
        }
    }

    /** Highlights, Shadows and Clarity through local tone mapping and the mapper together, as photo and viewfinder run them. */
    @Test fun localAndGlobalPartsPullTheSameWay() {
        for (m in mappers) for (past in listOf(-1f, .8f, 4f)) for (night in listOf(0f, 1f)) {
            val w = Ltm.window(m); val dark = w.low - past; val bright = w.high + past
            val grid = Ltm.reduce(640, 480) { x, _ -> .18f * 2f.pow(if (x < 320) dark else bright) }
            fun shown(c: ToneControl, v: Float, ev: Float): Float {
                val s = c.write(start(m), v)
                val f = Ltm.solve(grid, w, GlesLtm.photoSettings(s), night)
                return code(s, (ev + Ltm.gainEv(f, ev, ev)).toDouble())
            }
            for ((c, ev) in listOf(ToneControl.HIGHLIGHTS to minOf(bright, 3f), ToneControl.SHADOWS to maxOf(dark, -4f))) {
                val codes = listOf(-1f, -.5f, 0f, .5f, 1f).map { shown(c, it, ev) }
                println("LOCAL+GLOBAL $m $c past $past night $night: " + codes.joinToString(" ") { "%.0f".format(it) })
                assertTrue("$m $c past $past night $night $codes", codes.zipWithNext().all { (a, b) -> b > a })
            }
        }
    }

    @Test fun zeroIsAutomaticLocalToneMapping() {
        for (m in mappers) {
            assertEquals(LtmSettings(strength = Ltm.autoStrength(m)), GlesLtm.photoSettings(start(m)))
            fun contrast(v: Float) = GlesLtm.photoSettings(ToneControl.CLARITY.write(start(m), v)).let { it.localContrast + it.detail - 1f }
            assertEquals(.5f, contrast(1f), 1e-6f); assertEquals(-.5f, contrast(-1f), 1e-6f)
        }
    }

    @Test fun boundsDropBadValues() = assertEquals(ToneZones(0f, 1f, -1f), ToneZones(Float.NaN, 4f, -4f).bounded())
}
