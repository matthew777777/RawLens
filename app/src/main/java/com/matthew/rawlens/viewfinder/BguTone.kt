// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * JPEG look of the BGU viewfinder, on its low-res frame: camera to scene ACEScg, local tone mapping
 * ([Ltm]), then the baked tone LUT of the RAW viewfinder ([VfToneLut]), so every mapper, its
 * sliders and LTM show here exactly as there. The bilateral grid carries the result to full size,
 * so this costs a few ms of the fit thread whatever the display size.
 *
 * [setLook] and the two inputs may come from any thread; [develop] belongs to the fit thread.
 */
internal class BguTone(cacheDir: File?) {
    private class Look(val lut: JpegOutputSettings, val mapper: PhotoToneMapper, val ltm: LtmSettings?)

    private val luts = VfToneLutGl(cacheDir)
    @Volatile private var look = look(JpegOutputSettings())
    /** LTM inputs ([Ltm.night], [Ltm.quadNoise]); noise NaN = not measured yet. */
    @Volatile var night = 0f
    @Volatile var noise = Float.NaN

    private var baking: Look? = null
    private var previous: Ltm.Field? = null
    private var solved: LtmSettings? = null
    private var scene = FloatArray(0)

    /** Only remembered here: the LUT is baked once a frame needs it, not while the engine is idle. */
    fun setLook(settings: JpegOutputSettings) {
        look = look(settings.resolvedForPlatform())
    }

    /** This surface shows sRGB. */
    private fun look(r: JpegOutputSettings) = Look(VfToneLutGl.toneOnly(r).copy(displayP3 = false), r.toneMapper,
        if (r.localToneMapping) GlesLtm.photoSettings(r) else null)

    val wantsLtm: Boolean get() = look.ltm != null

    fun live(camToAces: FloatArray, exposureEv: Float): LtmLive? {
        val l = look
        return LtmLive(l.mapper, l.ltm ?: return null, night, noise, LtmLive.luma(camToAces, exposureEv))
    }

    /** Planar encoded sRGB into [out]. False until the first LUT exists: the native look serves until then. */
    fun develop(
        quad: FloatArray, w: Int, h: Int, lens: FloatArray, lensCols: Int, lensRows: Int,
        camToAces: FloatArray, white: FloatArray, exposureEv: Float, iparams: IntArray, out: FloatArray
    ): Boolean {
        val l = look
        if (l !== baking) { luts.request(l.lut); baking = l }
        val lut = luts.cpu() ?: return false
        if (scene.size != w * h * 3) scene = FloatArray(w * h * 3)
        scene(quad, w, h, lens, lensCols, lensRows, camToAces, white, exposureEv, iparams, scene)
        if (l.ltm == null) previous = null
        else {
            // As in the RAW viewfinder: ease scene changes, show a moved slider at once.
            previous = localToneMap(scene, w, h, Ltm.window(l.mapper), l.ltm, night, noise,
                previous, if (l.ltm == solved) CURVE_BLEND else 1f)
        }
        solved = l.ltm
        val n = w * h
        for (i in 0 until n) VfToneLut.lookupInto(lut, scene[i], scene[n + i], scene[2 * n + i], out, i, n)
        return true
    }

    /** What the tone LUT of this look is baked from, for a viewfinder with its own [VfToneLutGl]. */
    val toneSettings: JpegOutputSettings get() = look.lut

    /** LTM of planar scene-linear [scene] (used up), for a viewfinder that applies it itself. Fit thread. */
    fun solveLtm(scene: FloatArray, w: Int, h: Int, blend: Float): Ltm.Field? {
        val l = look
        if (l.ltm == null) previous = null
        else previous = localToneMap(scene, w, h, Ltm.window(l.mapper), l.ltm, night, noise, previous,
            if (l.ltm == solved) blend else 1f)
        solved = l.ltm
        return previous
    }

    /**
     * Our look on the grey axis as (in, out) pairs for the ISP's tone curve: [white] is what a clipped
     * sensor gives, in scene ACEScg. LTM joins with what it does to a large even area. Null before the
     * first LUT. Fit thread.
     */
    fun greyCurve(maxPoints: Int, white: FloatArray, ltm: Ltm.Field?): FloatArray? {
        val l = look
        if (l !== baking) { luts.request(l.lut); baking = l }
        val lut = luts.cpu() ?: return null
        val out = FloatArray(3)
        return IspCurve.sampled(maxPoints) { x ->
            var gain = x
            if (ltm != null && ltm.active) {
                val light = Ltm.light(white[0] * x, white[1] * x, white[2] * x)
                gain *= Math.pow(2.0, Ltm.gainEv(ltm, light, light).toDouble()).toFloat()
            }
            VfToneLut.lookupInto(lut, white[0] * gain, white[1] * gain, white[2] * gain, out, 0, 1)
            0.2126f * out[0] + 0.7152f * out[1] + 0.0722f * out[2]
        }
    }

    companion object {
        private const val CURVE_BLEND = 0.2f
        /** Px per LTM cell on the CPU frame: the bilateral blur stays a few ms. */
        private const val CELL = 4

        /** Scene-linear ACEScg, planar: the JPEG branch of bgu_look up to its tone step. */
        fun scene(
            quad: FloatArray, w: Int, h: Int, lens: FloatArray, lensCols: Int, lensRows: Int,
            camToAces: FloatArray, white: FloatArray, exposureEv: Float, ip: IntArray, out: FloatArray
        ) {
            val n = w * h
            val cells = lensCols * lensRows
            val gain = Math.pow(2.0, exposureEv.toDouble()).toFloat()
            val shade = ip[BguLook.IP_APPLY_LENS] != 0
            val spanX = max(ip[BguLook.IP_AR] - ip[BguLook.IP_AL] - 1, 1).toFloat()
            val spanY = max(ip[BguLook.IP_AB] - ip[BguLook.IP_AT] - 1, 1).toFloat()
            for (y in 0 until h) {
                val qy = ip[BguLook.IP_QB_Y] + y * ip[BguLook.IP_LOW_STEP]
                val ty = ((qy - ip[BguLook.IP_AT]) / spanY).coerceIn(0f, 1f) * (lensRows - 1)
                val y0 = min(floor(ty).toInt(), lensRows - 1); val y1 = min(y0 + 1, lensRows - 1); val fy = ty - y0
                val odd = ((qy + ip[BguLook.IP_GREEN_ROW]) and 1) != 0
                for (x in 0 until w) {
                    val i = y * w + x
                    var r = quad[i]; var g0 = quad[n + i]; var g1 = quad[2 * n + i]; var b = quad[3 * n + i]
                    if (shade) {
                        val qx = ip[BguLook.IP_QB_X] + x * ip[BguLook.IP_LOW_STEP]
                        val tx = ((qx - ip[BguLook.IP_AL]) / spanX).coerceIn(0f, 1f) * (lensCols - 1)
                        val x0 = min(floor(tx).toInt(), lensCols - 1); val x1 = min(x0 + 1, lensCols - 1); val fx = tx - x0
                        fun at(ch: Int): Float {
                            val o = ch * cells
                            val top = mix(lens[o + y0 * lensCols + x0], lens[o + y0 * lensCols + x1], fx)
                            return mix(top, mix(lens[o + y1 * lensCols + x0], lens[o + y1 * lensCols + x1], fx), fy)
                        }
                        r *= at(0)
                        g0 *= at(if (odd) 2 else 1)
                        g1 *= at(if (odd) 1 else 2)
                        b *= at(3)
                    }
                    r = max(r, 0f); b = max(b, 0f)
                    var g = max((g0 + g1) * 0.5f, 0f)
                    // Clipped highlights go to white, not pink.
                    val clip = smoothClip(max(r, max(g, b)))
                    r = mix(r, white[0], clip) * gain
                    g = mix(g, white[1], clip) * gain
                    b = mix(b, white[2], clip) * gain
                    for (c in 0..2) out[c * n + i] = camToAces[c] * r + camToAces[3 + c] * g + camToAces[6 + c] * b
                }
            }
        }

        /** [Ltm] in place on planar [scene]. The frame is tiny: a cell is 4 x 4 pixels, all 16 splatted. */
        fun localToneMap(
            scene: FloatArray, w: Int, h: Int, window: Ltm.Window, settings: LtmSettings, night: Float, noise: Float,
            previous: Ltm.Field?, blend: Float
        ): Ltm.Field? {
            val gw = w / CELL
            val gh = h / CELL
            if (gw < 1 || gh < 1) return null
            val n = w * h
            val light = FloatArray(n) { Ltm.light(scene[it], scene[n + it], scene[2 * n + it]) }
            val grid = Ltm.Grid(gw, gh, CELL, FloatArray(gw * gh), FloatArray(gw * gh))
            for (y in 0 until gh) for (x in 0 until gw) {
                val c = y * gw + x
                for (v in 0 until CELL) for (u in 0 until CELL) {
                    val l = light[(y * CELL + v) * w + x * CELL + u]
                    grid.mean[c] += l / (CELL * CELL)
                    grid.splat(c, l, 1f / (CELL * CELL))
                }
            }
            val field = Ltm.solve(grid, window, settings, night,
                LtmLive.knownNoise(noise), previous, if (previous == null) 1f else blend)
            if (!field.active) return field
            for (y in 0 until h) for (x in 0 until w) {
                val i = y * w + x
                val ev = Ltm.gainAt(field, x, y, light[i])
                val gain = Math.pow(2.0, ev.toDouble()).toFloat()
                scene[i] *= gain; scene[n + i] *= gain; scene[2 * n + i] *= gain
            }
            return field
        }

        private fun mix(a: Float, b: Float, t: Float) = a + (b - a) * t
        private fun smoothClip(v: Float): Float {
            val t = ((v - 0.70f) / 0.29f).coerceIn(0f, 1f)
            return t * t * (3f - 2f * t)
        }
    }
}
