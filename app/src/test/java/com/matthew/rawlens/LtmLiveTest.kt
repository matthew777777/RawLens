// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.Image
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.pow
import org.junit.Assert.*
import org.junit.Test
import org.mockito.Mockito

/** The fallback viewfinder and the scopes run the same local tone mapping as photo and RAW viewfinder. */
class LtmLiveTest {
    private val white = floatArrayOf(1f, 1f, 1f)
    private val identity = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private fun grey(ev: Float) = .18f * 2f.pow(ev)

    @Test fun fastLookupIsTheReferenceLookup() {
        val lut = VfToneLut.draft(JpegOutputSettings())
        val rnd = java.util.Random(5)
        val out = FloatArray(9)
        repeat(3000) { n ->
            val a = if (n == 0) FloatArray(3) else FloatArray(3) { 2f.pow(-14f + 22f * rnd.nextFloat()) * if (rnd.nextInt(9) == 0) -1f else 1f }
            VfToneLut.lookupInto(lut, a[0], a[1], a[2], out, 1, 3)
            val e = VfToneLut.lookup(lut, a)
            for (c in 0..2) assertEquals(e[c], out[1 + 3 * c], 2e-5f)
        }
    }

    @Test fun fallbackSceneAppliesShadingMatrixExposureAndClipWhite() {
        // 2 x 2 map over a 101 px wide area; the frame's second row is an odd sensor row.
        val lens = FloatArray(16) { 1f + (it / 4) + (it % 4) * .25f }
        val ip = IntArray(BguLook.IP_COUNT).also {
            it[BguLook.IP_APPLY_LENS] = 1; it[BguLook.IP_LOW_STEP] = 25; it[BguLook.IP_AR] = 101; it[BguLook.IP_AB] = 101
        }
        val aces = floatArrayOf(.5f, .1f, .2f, .3f, .6f, .1f, .2f, .3f, .7f)
        val quad = FloatArray(16) { .02f + .004f * it }
        val out = FloatArray(12)
        BguTone.scene(quad, 2, 2, lens, 2, 2, aces, white, 1f, ip, out)
        for (y in 0..1) for (x in 0..1) {
            fun gain(ch: Int) = 1f + ch + .25f * (x * .25f + 2 * y * .25f)
            val i = y * 2 + x
            val r = quad[i] * gain(0)
            val g = (quad[4 + i] * gain(if (y == 1) 2 else 1) + quad[8 + i] * gain(if (y == 1) 1 else 2)) / 2
            val b = quad[12 + i] * gain(3)
            for (c in 0..2) assertEquals("$x $y $c", 2 * (aces[c] * r + aces[3 + c] * g + aces[6 + c] * b), out[c * 4 + i], 1e-5f)
        }
        // One clipped channel: the neutral white, not a tint.
        BguTone.scene(floatArrayOf(.3f, 1f, 1f, .4f), 1, 1, lens, 2, 2, identity, floatArrayOf(.9f, .8f, .7f), 0f, IntArray(11), out)
        assertArrayEquals(floatArrayOf(.9f, .8f, .7f), out.copyOf(3), 1e-6f)
    }

    /** Output of cpp/bgu_cpu.cpp look() for this frame with plain AgX: shading, green phase, matrix layout, exposure. */
    @Test fun fallbackStartsFromTheNativeLooksScene() {
        val native = floatArrayOf(
            58.09f, 127.90f, 153.46f, 127.74f, 174.08f, 197.42f, 163.86f, 195.15f, 118.01f, 193.99f, 215.00f, 167.29f,
            207.51f, 226.67f, 193.62f, 222.52f, 165.17f, 209.63f, 232.63f, 195.23f, 217.51f, 142.09f, 211.20f, 223.10f,
            80.83f, 117.97f, 101.96f, 128.96f, 157.64f, 110.15f, 158.66f, 174.25f, 133.08f, 180.55f, 173.13f, 162.09f,
            189.92f, 158.02f, 183.69f, 178.12f, 170.26f, 197.90f, 156.25f, 189.11f, 202.72f, 168.87f, 202.05f, 195.75f,
            114.95f, 140.88f, 90.84f, 159.99f, 177.74f, 136.85f, 181.93f, 126.60f, 169.13f, 200.17f, 158.20f, 187.83f,
            128.59f, 180.56f, 202.47f, 160.34f, 197.67f, 209.88f, 184.72f, 207.96f, 155.40f, 201.78f, 212.36f, 178.67f,
        )
        val w = 6; val h = 4; val n = w * h
        val quad = FloatArray(n * 4) { .002f + .0005f * ((it * 37) % 97) * (1 + (it % n) / 3) }
        val lens = FloatArray(24) { 1f + .07f * ((it * 5) % 11) }
        val aces = floatArrayOf(1.1f, .12f, .05f, .5f, .95f, .1f, .15f, .06f, 1.3f)
        val scene = FloatArray(n * 3)
        BguTone.scene(quad, w, h, lens, 3, 2, aces, floatArrayOf(.6f, 1f, .7f), 1.5f,
            intArrayOf(1, 0, 1, 1, 40, 31, 15, 8, 4, 160, 120), scene)
        val agx = JpegOutputSettings(toneMapper = PhotoToneMapper.AGX, shadowLift = 0f, highlightRecovery = 0f, displayP3 = false)
        for (i in 0 until n) {
            val e = VfToneLut.encode(floatArrayOf(scene[i], scene[n + i], scene[2 * n + i]), agx)
            for (c in 0..2) assertEquals("$i $c", native[c * n + i], e[c] * 255f, 1f)
        }
    }

    /** Dark left, bright right, as the shared tests of [Ltm]; [scale] px per unit. */
    private fun edge(x: Float): Float = if (x < .5f) -5f + x else 4f + x

    @Test fun fallbackMatchesThePhotosGain() {
        for (m in PhotoToneMapper.entries) {
            val s = JpegOutputSettings(toneMapper = m)
            val window = Ltm.window(m)
            val photo = Ltm.solve(Ltm.reduce(2040, 1536) { x, _ -> grey(edge(x / 2040f)) }, window, GlesLtm.photoSettings(s), noise = .02f)
            val w = 136; val h = 102
            val scene = FloatArray(w * h * 3) { grey(edge((it % w + .5f) / w)) }
            val before = scene.copyOf()
            val field = BguTone.localToneMap(scene, w, h, window, GlesLtm.photoSettings(s), 0f, .02f, null, 1f)!!
            assertTrue("$m", field.active)
            var worst = 0f
            for (x in 0 until w) {
                val i = h / 2 * w + x
                val ev = kotlin.math.log2(scene[i] / before[i])
                val px = ((x + .5f) * 15).toInt()
                val expected = Ltm.gainAt(photo, px, 768, Ltm.light(before[i], before[i], before[i]))
                worst = maxOf(worst, abs(ev - expected))
                assertEquals(scene[i] / before[i], scene[w * h + i] / before[w * h + i], 1e-4f)
            }
            println("FALLBACK $m worst %.3f EV, gains dark %.2f bright %.2f".format(worst,
                kotlin.math.log2(scene[h / 2 * w + 10] / before[h / 2 * w + 10]), kotlin.math.log2(scene[h / 2 * w + 126] / before[h / 2 * w + 126])))
            assertTrue("$m $worst", worst < .12f)
        }
    }

    private val blackLevel = 64
    private val whiteLevel = 4095
    /** RGGB frame: normalized level per quad column, the same in every channel. */
    private fun frame(w: Int, h: Int, level: (Int) -> Float): Pair<Image, Image.Plane> {
        val bytes = ByteBuffer.allocate(w * h * 2).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w)
            bytes.putShort((y * w + x) * 2, (blackLevel + level(x / 2) * (whiteLevel - blackLevel)).toInt().toShort())
        val image = Mockito.mock(Image::class.java)
        val plane = Mockito.mock(Image.Plane::class.java)
        Mockito.`when`(image.width).thenReturn(w); Mockito.`when`(image.height).thenReturn(h)
        Mockito.`when`(plane.buffer).thenReturn(bytes)
        Mockito.`when`(plane.rowStride).thenReturn(w * 2); Mockito.`when`(plane.pixelStride).thenReturn(2)
        return image to plane
    }

    private val ev = 2f
    private fun live(s: JpegOutputSettings, night: Float = 0f) =
        LtmLive(s.toneMapper, GlesLtm.photoSettings(s), night, .001f, LtmLive.luma(identity, ev))

    private fun histogram(s: JpegOutputSettings, ltm: LtmLive?, bright: Float = .9f): RgbHistogram {
        val (image, plane) = frame(512, 384) { if (it < 128) grey(-4.5f) / 4f else bright }
        val black = IntArray(4) { blackLevel }
        return RawHistogramSampler.sample(image, plane, 0, black, whiteLevel,
            AgxDisplayTransform.buildScopeLut(s, exposureEv = ev.toDouble()), 0.0, ltm)!!
    }

    private fun mean(bins: IntArray, from: Int, to: Int): Double =
        (from until to).sumOf { it * bins[it].toDouble() } / (from until to).sumOf { bins[it] }.coerceAtLeast(1)

    @Test fun onScreenScopeAgreesWithTheFullSampler() {
        val (image, plane) = frame(512, 384) { if (it < 128) grey(-4.5f) / 4f else .9f }
        Mockito.`when`(image.planes).thenReturn(arrayOf(plane))
        val black = IntArray(4) { blackLevel }
        val s = JpegOutputSettings()
        val lut = AgxDisplayTransform.buildScopeLut(s, exposureEv = ev.toDouble())
        for (ltm in listOf(null, live(s))) {
            val full = RawHistogramSampler.sample(image, plane, 0, black, whiteLevel, lut, 0.0, ltm)!!.green
            val fast = ScopeSampler.sample(image, 0, black, whiteLevel, ScopeMode.HISTOGRAM, lut, ltm)!!.histogram!!.green
            fun mean(bins: IntArray, from: Double, to: Double): Double {
                val at = bins.indices.filter { (it + .5) / bins.size in from..to }
                return at.sumOf { (it + .5) / bins.size * bins[it] } / at.sumOf { bins[it] }.coerceAtLeast(1)
            }
            assertEquals("dark $ltm", mean(full, 0.0, .5), mean(fast, 0.0, .5), .02)
            assertEquals("bright $ltm", mean(full, .5, 1.0), mean(fast, .5, 1.0), .02)
            // The waveform blends its local gains from a coarse grid.
            val wave = ScopeSampler.sample(image, 0, black, whiteLevel, ScopeMode.WAVEFORM, lut, ltm)!!.waveform!!
            val bins = IntArray(wave.levels) { l -> (0 until wave.columns).sumOf { wave.green[it * wave.levels + l] } }
            assertEquals("wave dark $ltm", mean(full, 0.0, .5), mean(bins, 0.0, .5), .025)
            assertEquals("wave bright $ltm", mean(full, .5, 1.0), mean(bins, .5, 1.0), .025)
        }
    }

    @Test fun histogramFollowsLocalToneMappingAndItsSliders() {
        for (m in PhotoToneMapper.entries) {
            fun look(h: Float, sh: Float) = JpegOutputSettings(toneMapper = m,
                toneLook = ToneLookSettings(zones = MapperZones().with(m, ToneZones(shadows = sh, highlights = h))))
            val base = look(0f, 0f)
            val plain = histogram(base, null)
            val local = histogram(base, live(base))
            fun dark(h: RgbHistogram) = mean(h.luminance, 0, 32)
            fun bright(h: RgbHistogram) = mean(h.luminance, 32, 64)
            println("SCOPE $m dark %.1f -> %.1f, bright %.1f -> %.1f".format(dark(plain), dark(local), bright(plain), bright(local)))
            assertEquals("$m", plain.luminance.sum(), local.luminance.sum())
            assertTrue("$m", dark(local) > dark(plain) && bright(local) < bright(plain))
            // Same curve for both, only the local part changes with the slider.
            val more = histogram(base, live(look(-1f, 1f)))
            assertTrue("$m", dark(more) >= dark(local) && bright(more) <= bright(local))
            assertEquals("$m night", dark(plain), dark(histogram(base, live(base, night = 1f))), .01)
        }
    }

    @Test fun scopesAreUntouchedWhereLocalToneMappingHasNothingToDo() {
        val s = JpegOutputSettings()
        val (image, plane) = frame(512, 384) { .01f + .00005f * it }
        val lut = AgxDisplayTransform.buildScopeLut(s, exposureEv = ev.toDouble())
        val black = IntArray(4) { blackLevel }
        for (l in listOf(live(s), LtmLive(s.toneMapper, LtmSettings(strength = 0f), 0f, .001f, LtmLive.luma(identity, ev)))) {
            assertArrayEquals(RawHistogramSampler.sample(image, plane, 0, black, whiteLevel, lut, 0.0)!!.luminance,
                RawHistogramSampler.sample(image, plane, 0, black, whiteLevel, lut, 0.0, l)!!.luminance)
            assertArrayEquals(RawWaveformSampler.sample(image, plane, 0, black, whiteLevel, lut, 0.0)!!.green,
                RawWaveformSampler.sample(image, plane, 0, black, whiteLevel, lut, 0.0, l)!!.green)
        }
        // A linear RAW scope never gets it.
        assertArrayEquals(RawHistogramSampler.sample(image, plane, 0, black, whiteLevel, null, 0.0)!!.red,
            RawHistogramSampler.sample(image, plane, 0, black, whiteLevel, null, 0.0, live(s))!!.red)
    }

    @Test fun waveformKeepsBrightAndDarkSidesInPlace() {
        val s = JpegOutputSettings()
        val (image, plane) = frame(512, 384) { if (it < 128) grey(-4.5f) / 4f else .9f }
        val lut = AgxDisplayTransform.buildScopeLut(s, exposureEv = ev.toDouble())
        fun level(l: LtmLive?, columns: IntRange): Double {
            val w = RawWaveformSampler.sample(image, plane, 0, IntArray(4) { blackLevel }, whiteLevel, lut, 0.0, l)!!
            var sum = 0.0; var count = 0
            for (c in columns) for (v in 0 until w.levels) { sum += v * w.green[c * w.levels + v]; count += w.green[c * w.levels + v] }
            return sum / count
        }
        val columns = RawWaveformSampler.columnOf(511, 512) + 1
        assertTrue(level(live(s), 0 until columns / 3) > level(null, 0 until columns / 3))
        assertTrue(level(live(s), columns * 2 / 3 until columns) < level(null, columns * 2 / 3 until columns))
    }
}
