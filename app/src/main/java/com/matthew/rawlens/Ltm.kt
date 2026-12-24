// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** User side of [Ltm]; 0..1 unless noted. The defaults are the automatic look. */
internal data class LtmSettings(
    val strength: Float = 1f,
    val highlights: Float = 1f,
    val shadows: Float = 1f,
    /** Extra contrast around the base, independent of [strength]. */
    val localContrast: Float = 0f,
    /** 1 keeps all detail. */
    val detail: Float = 1f,
    /** Gaussian radius of the base, part of the long edge. */
    val radius: Float = 0.04f
)

/**
 * Local tone mapping shared by all display mappers, on the exposed scene-linear frame, for the
 * saved photo and the RAW viewfinder alike ([GlesLtm] runs it on the GPU, shaders/ltm/ltm.glsl).
 *
 * Light is L = log2 luminance in EV from middle grey. Per grid cell (long edge <= [GRID]) the
 * reduce keeps the mean of L and a noise sigma, and splats its 16 taps linearly into [Z_BINS]
 * bins of 1 EV (weight, weight x L): a bilateral grid (Chen, Paris & Durand 2007), so the cost per
 * cell is fixed. The grid is blurred in x, y and light ([RANGE_K]); per pixel:
 *
 *   base = slice(x, y, L) = sum / weight;   gain EV = curve(base) - base;   RGB *= 2^gain
 *
 * Each pixel reads the base of its own light layer, so texture right beside a strong edge keeps
 * its contrast (the guided filter this replaced kept 59 % of it beside a 6 EV edge) and the gain
 * does not bleed across the edge.
 *
 * Only the base is compressed, RGB is scaled together, and the curve is x / (1 + c x) on each side
 * of grey, so it is monotone. It compresses only what lies outside the [Window] the chosen mapper
 * shows by itself. This object is the CPU twin of the shaders: same taps, same histograms.
 * Reference and tuning: tools/color/ltm.
 */
internal object Ltm {
    const val GRID = 128
    /** Noise is measured on boxes of long edge / this: one Bayer quad of a 12 MP frame. */
    const val NOISE_EDGE = 2040
    const val FLOOR = 1f / 16384f
    const val GREY_LOG2 = -2.4739312f
    const val YR = 0.2722287f
    const val YG = 0.6740818f
    const val YB = 0.0536895f
    /** Quad-scale noise of the RAW viewfinder -> noise the saved photo measures (12 DNGs, 0.91-0.95). */
    const val VF_NOISE_RATIO = 0.93f
    /** Bilateral grid: bin k holds light [Z_LO] + k EV. */
    const val Z_LO = -12f
    const val Z_BINS = 24
    /** Light blur, sigma 1.5 EV, 4 bins each side; zero beyond the end bins. */
    val RANGE_K = floatArrayOf(1f, 0.8007374f, 0.4111123f, 0.1353353f, 0.0285655f)
    const val RANGE_RADIUS = 4
    const val RANGE_SUM = 3.751501f
    /** Weight (a cell's taps sum to 1) under which the base falls back to the pixel's own light. */
    const val SUPPORT_EPS = 1e-3f
    private const val MIN_SLOPE = 0.4f          // slope of the curve at the end of the scene range
    private const val MAX_LIFT = 2f             // EV
    private const val NOISE_VISIBLE = 0.012f    // display noise (sigma, encoded 0..1) a lifted shadow may show
    private const val WINDOW_LOW = 0.10f        // encoded grey
    private const val WINDOW_HIGH = 0.825f      // of the mapper's own peak: AgX never reaches white
    /** Auto highlight amount; shadows stay at 1. User choice 2026-12-20 ('hybrid', ~/RawLens-prior/ltm/grid_hybrid). */
    const val AUTO_HIGHLIGHTS = 1.125f
    const val RAMP_LO = -9f
    const val RAMP_STEP = 0.01f
    const val RAMP_SIZE = 1701
    // Histograms of the GPU solve.
    const val CELL_BINS = 64                    // cell L, 4 per EV from CELL_LO
    const val CELL_LO = -12f
    const val NOISE_BINS = 256                  // sqrt of the cell noise, 0..1
    const val BASE_BINS = 1024                  // base, 64 per EV from CELL_LO
    const val BASE_PER_EV = 64f

    /** Share of the full effect in Auto: AgX is soft by itself. */
    fun autoStrength(mapper: PhotoToneMapper) = if (mapper == PhotoToneMapper.AGX) 0.5f else 1f

    /** Most of the automatic amount a look may ask for ([ToneZones.ltm]); the curve's own caps still hold. */
    const val MAX_AMOUNT = 2f

    /** strength x highlights x [AUTO_HIGHLIGHTS], 0..[MAX_AMOUNT]. */
    fun highlightAmount(s: LtmSettings): Float =
        (s.strength.coerceIn(0f, MAX_AMOUNT) * s.highlights.coerceIn(0f, MAX_AMOUNT) * AUTO_HIGHLIGHTS).coerceIn(0f, MAX_AMOUNT)

    /** strength x shadows, none at night ([night]), 0..[MAX_AMOUNT]. */
    fun shadowAmount(s: LtmSettings, night: Float): Float =
        (s.strength.coerceIn(0f, MAX_AMOUNT) * s.shadows.coerceIn(0f, MAX_AMOUNT)).coerceIn(0f, MAX_AMOUNT) *
            (1f - night.coerceIn(0f, 1f))

    /** 0 day .. 1 full night, from the develop meter's scene EV100 and night look: the dark stays dark. */
    fun night(sceneEv100: Double, nightLook: Float): Float {
        if (!sceneEv100.isFinite()) return 0f
        val t = (-SceneExposureModel.nightOffset(sceneEv100) / SceneExposureModel.NIGHT_DEPTH).toFloat()
        return (t * nightLook).coerceIn(0f, 1f)
    }

    /** Scene range (EV from grey) a mapper shows with its default look, and the slope of its grey ramp. */
    class Window(val low: Float, val high: Float, val slope: FloatArray)

    private val windows = java.util.concurrent.ConcurrentHashMap<PhotoToneMapper, Window>()

    /** From the mapper's CPU twin. Default look on purpose: LTM must not undo the user's own tone controls. */
    fun window(mapper: PhotoToneMapper): Window = windows.getOrPut(mapper) {
        val p = AgxDisplayTransform.Prepared(JpegOutputSettings(toneMapper = mapper, displayP3 = false))
        val v = FloatArray(RAMP_SIZE) {
            val x = 0.18f * 2f.pow(RAMP_LO + it * RAMP_STEP)
            VfToneLut.bakeValue(floatArrayOf(x, x, x), p)[1].coerceIn(0f, 1f)
        }
        val top = WINDOW_HIGH * v.last()
        Window(
            RAMP_LO + RAMP_STEP * v.indexOfFirst { it >= WINDOW_LOW },
            RAMP_LO + RAMP_STEP * v.indexOfFirst { it >= top },
            FloatArray(RAMP_SIZE) {
                val lo = max(it - 1, 0); val hi = min(it + 1, RAMP_SIZE - 1)
                (v[hi] - v[lo]) / ((hi - lo) * RAMP_STEP)
            }
        )
    }

    /**
     * Per cell: mean L, noise sigma of L at box scale, and the splats [weight] and [sum] (index
     * (z * height + y) * width + x, [Z_BINS] layers); fill them with [splat].
     */
    class Grid(val width: Int, val height: Int, val cell: Int,
               val mean: FloatArray, val noise: FloatArray,
               val weight: FloatArray = FloatArray(width * height * Z_BINS),
               val sum: FloatArray = FloatArray(width * height * Z_BINS)) {
        /** Adds light [l] with weight [w] to cell [i] (y * width + x): linear between the two nearest bins. */
        fun splat(i: Int, l: Float, w: Float) {
            val n = width * height
            val z = (l - Z_LO).coerceIn(0f, Z_BINS - 1f)
            val z0 = min(z.toInt(), Z_BINS - 2)
            val f = z - z0
            weight[z0 * n + i] += w * (1f - f); sum[z0 * n + i] += w * (1f - f) * l
            weight[(z0 + 1) * n + i] += w * f; sum[(z0 + 1) * n + i] += w * f * l
        }
    }

    /** Everything the per-pixel step needs; [weight] and [sum] are the blurred grid, read with [base]. */
    class Field(
        val width: Int, val height: Int, val cell: Int, val weight: FloatArray, val sum: FloatArray,
        val highlight: Float, val shadow: Float, val maxLift: Float, val contrast: Float,
        val sceneLow: Float, val sceneHigh: Float, val noise: Float
    ) {
        /** False: every gain is 0 and the frame can go to the mapper unchanged. */
        val active: Boolean get() = highlight > 0f || shadow > 0f || contrast != 0f
    }

    fun cellSize(width: Int, height: Int): Int = max(1, (max(width, height) + GRID - 1) / GRID)
    fun boxSize(width: Int, height: Int): Int = max(1, (max(width, height).toFloat() / NOISE_EDGE).roundToInt())

    /** Tap [n] (0..15, row-major 4 x 4) of a cell of size [s]: corner of its 2 x 2 boxes of [b] px, staggered. */
    fun tapX(n: Int, s: Int, b: Int): Int = (n % 4) * s / 4 + ((n / 4) and 1) * max(s / 4 - 2 * b, 0)
    fun tapY(n: Int, s: Int, b: Int): Int = (n / 4) * s / 4 + ((n % 4) and 1) * max(s / 4 - 2 * b, 0)

    fun luminance(r: Float, g: Float, b: Float): Float {
        val y = YR * r + YG * g + YB * b
        return if (y > 0f) y else 0f                    // NaN and negatives count as black
    }

    /** L of a luminance that is already >= 0. */
    fun light(y: Float): Float = (if (y > 0f) kotlin.math.log2(y + FLOOR) else -14f) - GREY_LOG2

    fun light(r: Float, g: Float, b: Float): Float = light(luminance(r, g, b))

    /** CPU twin of the reduce shader. [luminance] returns linear luminance at x, y (cleaned here). */
    fun reduce(width: Int, height: Int, luminance: (Int, Int) -> Float): Grid {
        val s = cellSize(width, height)
        val b = boxSize(width, height)
        val w = width / s
        val h = height / s
        val mean = FloatArray(w * h)
        val noise = FloatArray(w * h)
        val grid = Grid(w, h, s, mean, noise)
        fun box(x: Int, y: Int): Float {
            var sum = 0f
            for (v in 0 until b) for (u in 0 until b) {
                val l = luminance(min(x + u, width - 1), min(y + v, height - 1))
                sum += if (l > 0f) l else 0f
            }
            return light(sum / (b * b))
        }
        ShardWorkers.forEachShard(h) { y0, y1 ->
            val sub = FloatArray(4)
            for (cy in y0 until y1) for (cx in 0 until w) {
                sub.fill(0f)
                var diff = 0f
                for (n in 0 until 16) {
                    val x = cx * s + tapX(n, s, b)
                    val y = cy * s + tapY(n, s, b)
                    val q0 = box(x, y); val q1 = box(x + b, y); val q2 = box(x, y + b); val q3 = box(x + b, y + b)
                    sub[(n / 8) * 2 + (n % 4) / 2] += (q0 + q1 + q2 + q3) * 0.0625f
                    diff += abs(q0 - q1 - q2 + q3)
                    grid.splat(cy * w + cx, (q0 + q1 + q2 + q3) * 0.25f, 1f / 16f)  // rows of a shard: no overlap
                }
                val i = cy * w + cx
                mean[i] = (sub[0] + sub[1] + sub[2] + sub[3]) * 0.25f
                noise[i] = diff * 0.0625f * 0.62665f    // |d| of 4 samples -> sigma
            }
        }
        return grid
    }

    /**
     * Noise the saved photo will measure, predicted from a RAW frame on the CPU: the same
     * per-cell statistic on Bayer quads ([quadLuminance] at quad x, y of a [quadsW] x [quadsH]
     * grid), on a sparse set of cells, times [VF_NOISE_RATIO]. The viewfinder's own frame is
     * subsampled, so its neighbours are far apart and its texture would read as noise.
     */
    fun quadNoise(quadsW: Int, quadsH: Int, cellsX: Int = 32, cellsY: Int = 24,
                  quadLuminance: (Int, Int) -> Float): Float {
        val s = cellSize(quadsW, quadsH)
        if (quadsW < 2 * s || quadsH < 2 * s) return Float.NaN
        val nx = min(cellsX, quadsW / s); val ny = min(cellsY, quadsH / s)
        val level = FloatArray(nx * ny); val noise = FloatArray(nx * ny)
        fun l(x: Int, y: Int) = light(quadLuminance(min(x, quadsW - 1), min(y, quadsH - 1)).let { if (it > 0f) it else 0f })
        for (cy in 0 until ny) for (cx in 0 until nx) {
            val ox = cx * (quadsW / s / nx) * s
            val oy = cy * (quadsH / s / ny) * s
            var sum = 0f; var diff = 0f
            for (n in 0 until 16) {
                val x = ox + tapX(n, s, 1); val y = oy + tapY(n, s, 1)
                val q0 = l(x, y); val q1 = l(x + 1, y); val q2 = l(x, y + 1); val q3 = l(x + 1, y + 1)
                sum += q0 + q1 + q2 + q3
                diff += abs(q0 - q1 - q2 + q3)
            }
            level[cy * nx + cx] = sum / 64f
            noise[cy * nx + cx] = diff * 0.0625f * 0.62665f
        }
        val dark = percentile(level.copyOf().also { it.sort() }, 0.25f)
        val cells = noise.filterIndexed { i, _ -> level[i] <= dark }.toFloatArray().also { it.sort() }
        return percentile(cells, 0.25f) * VF_NOISE_RATIO
    }

    /**
     * CPU twin of the grid passes. [night]: 0 day .. 1 full night ([night]). [noise] >= 0 replaces
     * the measured shadow noise (the viewfinder's [quadNoise]). [previous] and [blend] < 1 ease the
     * curve toward this frame's (live viewfinder).
     */
    fun solve(grid: Grid, window: Window, settings: LtmSettings = LtmSettings(), night: Float = 0f,
              noise: Float = -1f, previous: Field? = null, blend: Float = 1f): Field {
        val gw = grid.width; val gh = grid.height
        val n = gw * gh
        val sigma = settings.radius.coerceIn(0.005f, 0.2f) * max(gw, gh) / 2f
        val r = ceil(3 * sigma).toInt()
        val kernel = FloatArray(2 * r + 1) { exp(-((it - r) * (it - r)).toFloat() / (2f * sigma * sigma)) }
        val kSum = kernel.sum()
        val joint = IntArray(CELL_BINS * NOISE_BINS)
        for (i in 0 until n) joint[cellBin(grid.mean[i]) * NOISE_BINS + noiseBin(grid.noise[i])]++
        // Only the layers that hold light, and the blur's reach around them: a scene spans ~10 of 24 EV.
        var zMin = Z_BINS; var zMax = -1
        for (z in 0 until Z_BINS) for (i in 0 until n) if (grid.weight[z * n + i] != 0f) {
            zMin = min(zMin, z); zMax = max(zMax, z); break
        }
        val weight = FloatArray(n * Z_BINS)
        val sum = FloatArray(n * Z_BINS)
        if (zMax >= 0) {
            val z0 = max(zMin - RANGE_RADIUS, 0); val z1 = min(zMax + RANGE_RADIUS, Z_BINS - 1)
            for ((src, dst) in listOf(grid.weight to weight, grid.sum to sum)) {
                // As the GPU passes: x (1), light (4), y (2).
                val tx = FloatArray(n * Z_BINS)
                for (z in zMin..zMax) for (y in 0 until gh) for (x in 0 until gw) {
                    var acc = 0f
                    for (j in -r..r) acc += kernel[j + r] * src[z * n + y * gw + (x + j).coerceIn(0, gw - 1)]
                    tx[z * n + y * gw + x] = acc / kSum
                }
                val tz = FloatArray(n * Z_BINS)
                for (z in z0..z1) for (i in 0 until n) {
                    var acc = 0f
                    for (d in -RANGE_RADIUS..RANGE_RADIUS) {
                        val zz = z + d
                        if (zz in zMin..zMax) acc += RANGE_K[abs(d)] * tx[zz * n + i]
                    }
                    tz[z * n + i] = acc / RANGE_SUM
                }
                for (z in z0..z1) for (y in 0 until gh) for (x in 0 until gw) {
                    var acc = 0f
                    for (j in -r..r) acc += kernel[j + r] * tz[z * n + (y + j).coerceIn(0, gh - 1) * gw + x]
                    dst[z * n + y * gw + x] = acc / kSum
                }
            }
        }
        val base = IntArray(BASE_BINS)
        for (i in 0 until n) base[baseBin(sliceCell(weight, sum, n, i, grid.mean[i]))]++
        // Pass 3: curve.
        val low = quantile(base, n, 0.005f)
        val high = quantile(base, n, 0.995f)
        val sigmaN = if (noise >= 0f) noise else shadowNoise(joint, n)
        var ch = side(max(high, 0f), window.high, highlightAmount(settings))
        var cs = side(max(-low, 0f), -window.low, shadowAmount(settings, night))
        var cap = 0f
        if (cs > 0f) {
            cap = minOf(noiseLift(window, sigmaN, -low), MAX_LIFT, cs * low * low / (1f - cs * low))
            cs = cap / (-low * max(-low - cap, 1e-3f))
        }
        if (previous != null && blend < 1f) {
            val k = blend.coerceIn(0f, 1f)
            ch = previous.highlight + (ch - previous.highlight) * k
            cs = previous.shadow + (cs - previous.shadow) * k
            cap = previous.maxLift + (cap - previous.maxLift) * k
        }
        return Field(gw, gh, grid.cell, weight, sum, ch, cs, cap,
            settings.localContrast.coerceIn(0f, 1f) + settings.detail.coerceIn(0f, 1f) - 1f, low, high, sigmaN)
    }

    fun cellBin(l: Float): Int = ((l - CELL_LO) * 4f).toInt().coerceIn(0, CELL_BINS - 1)
    fun noiseBin(sigma: Float): Int = (sqrt(max(sigma, 0f)) * NOISE_BINS).toInt().coerceIn(0, NOISE_BINS - 1)
    fun baseBin(x: Float): Int = ((x - CELL_LO) * BASE_PER_EV).toInt().coerceIn(0, BASE_BINS - 1)

    private fun quantile(hist: IntArray, n: Int, q: Float): Float {
        val want = (q * n).toInt()
        var c = 0
        for (i in hist.indices) {
            c += hist[i]
            if (c > want) return CELL_LO + (i + 0.5f) / BASE_PER_EV
        }
        return CELL_LO + BASE_BINS / BASE_PER_EV
    }

    /** Lower quartile (flat cells) of the noise in the darkest quarter of the cells. */
    private fun shadowNoise(joint: IntArray, n: Int): Float {
        var c = 0; var last = CELL_BINS - 1; var dark = n
        for (i in 0 until CELL_BINS) {
            for (j in 0 until NOISE_BINS) c += joint[i * NOISE_BINS + j]
            if (c >= n / 4) { last = i; dark = c; break }
        }
        var m = 0
        for (j in 0 until NOISE_BINS) {
            for (i in 0..last) m += joint[i * NOISE_BINS + j]
            if (m >= dark / 4) { val r = (j + 0.5f) / NOISE_BINS; return r * r }
        }
        return 1f
    }

    /** Base at the centre of cell [i] for light [l]. */
    private fun sliceCell(weight: FloatArray, sum: FloatArray, n: Int, i: Int, l: Float): Float {
        val z = (l - Z_LO).coerceIn(0f, Z_BINS - 1f)
        val z0 = min(z.toInt(), Z_BINS - 2)
        val f = z - z0
        val w = weight[z0 * n + i] * (1f - f) + weight[(z0 + 1) * n + i] * f
        val s = sum[z0 * n + i] * (1f - f) + sum[(z0 + 1) * n + i] * f
        return (s + SUPPORT_EPS * l) / (w + SUPPORT_EPS)
    }

    /** CPU twin of the per-pixel shader step: gain in EV for light [l] with its [base] ([base]). */
    fun gainEv(field: Field, l: Float, base: Float): Float {
        val x = base
        val curve = if (x >= 0f) x / (1f + field.highlight * x) - x
            else min(x / (1f - field.shadow * x) - x, field.maxLift)
        return curve + field.contrast * (l - x).coerceIn(-1f, 1f)
    }

    /** Base for light [l] at pixel x, y: trilinear, as the clamped linear 3D sampler reads it. */
    fun base(field: Field, x: Int, y: Int, l: Float): Float {
        val w = field.width; val n = w * field.height
        val gx = ((x + 0.5f) / field.cell - 0.5f).coerceIn(0f, w - 1f)
        val gy = ((y + 0.5f) / field.cell - 0.5f).coerceIn(0f, field.height - 1f)
        val x0 = gx.toInt(); val y0 = gy.toInt()
        val x1 = min(x0 + 1, w - 1); val y1 = min(y0 + 1, field.height - 1)
        val fx = gx - x0; val fy = gy - y0
        val z = (l - Z_LO).coerceIn(0f, Z_BINS - 1f)
        val z0 = min(z.toInt(), Z_BINS - 2)
        val fz = z - z0
        fun bilinear(plane: FloatArray, o: Int): Float {
            val top = plane[o + y0 * w + x0] * (1 - fx) + plane[o + y0 * w + x1] * fx
            val bottom = plane[o + y1 * w + x0] * (1 - fx) + plane[o + y1 * w + x1] * fx
            return top * (1 - fy) + bottom * fy
        }
        val ws = bilinear(field.weight, z0 * n) * (1 - fz) + bilinear(field.weight, (z0 + 1) * n) * fz
        val ss = bilinear(field.sum, z0 * n) * (1 - fz) + bilinear(field.sum, (z0 + 1) * n) * fz
        return (ss + SUPPORT_EPS * l) / (ws + SUPPORT_EPS)
    }

    /** Gain at pixel x, y for light [l]. */
    fun gainAt(field: Field, x: Int, y: Int, l: Float): Float = gainEv(field, l, base(field, x, y, l))

    /** c of x / (1 + c x) that maps the scene [span] into the mapper's [room]; 0 = it fits already. */
    private fun side(span: Float, room: Float, amount: Float): Float {
        if (span <= room || amount <= 0f) return 0f
        return min((1f / room - 1f / span) * amount, (1f / sqrt(MIN_SLOPE) - 1f) / span)
    }

    /** Largest lift at [x] EV under grey that keeps log noise [sigma] under [NOISE_VISIBLE] on the display. */
    private fun noiseLift(window: Window, sigma: Float, x: Float): Float {
        for (i in 0 until RAMP_SIZE) {
            val ev = RAMP_LO + i * RAMP_STEP
            if (ev > 0f) break
            if (ev >= -x && window.slope[i] * sigma > NOISE_VISIBLE) return ev + x
        }
        return x
    }

    private fun percentile(sorted: FloatArray, q: Float): Float {
        if (sorted.isEmpty()) return 0f
        val p = q.toDouble() * (sorted.size - 1)
        val i = p.toInt()
        val f = (p - i).toFloat()
        return sorted[i] * (1 - f) + sorted[min(i + 1, sorted.size - 1)] * f
    }
}
