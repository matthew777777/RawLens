// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens
// Highlight compression adapted from Khronos PBR Neutral (2024 The Khronos Group, Inc.; Apache-2.0).

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

/**
 * Pure logic for the zero-copy GPU viewfinder path. No Android dependencies so the
 * eligibility rules, quad mapping and shader assembly stay unit-testable.
 *
 * GPU path: `Image.getHardwareBuffer()` → EGLImage import (see [VfEglImport]) →
 * `R16UI` texture sampled by an ESSL 3.00 fragment shader that performs the same
 * per-quad Bayer fetch + normalize as [VfCpuNeon.copy], then shares the exact
 * Reinhard/AgX tail with the CPU path (WYSIWYG parity by construction).
 */
internal object VfGpuImport {
    /** Consecutive GPU failures before the session sticks to the NEON fallback. */
    const val MAX_CONSECUTIVE_FAILURES = 3
    /** First Vulkan device-recovery attempt after the session latch. */
    const val VULKAN_RECOVER_INITIAL_DELAY_MS = 5000L
    /** Recovery backoff cap: a dead GPU costs one cheap reinit attempt per 30 s. */
    const val VULKAN_RECOVER_MAX_DELAY_MS = 30000L
    /** Preview-EV grid long edge in VF texels: at most 32×32 sampled quads. */
    const val PREVIEW_GRID = 32
    /** Preview-EV scratch capacity: 32×32 quads × 4 sites. */
    const val MAX_PREVIEW_SAMPLES = PREVIEW_GRID * PREVIEW_GRID * 4

    data class Eligibility(val eligible: Boolean, val reason: String)

    /**
     * Vulkan recovery backoff: double the delay per failed reinit, capped so a
     * permanently dead GPU is re-probed every 30 s. The viewfinder resets to
     * [VULKAN_RECOVER_INITIAL_DELAY_MS] on the next rendered Vulkan frame, so a
     * recovered device never inherits a stale backoff.
     */
    fun nextVulkanRecoverDelayMs(currentDelayMs: Long): Long {
        require(currentDelayMs > 0) { "Recovery delay must stay positive" }
        return (currentDelayMs * 2).coerceAtMost(VULKAN_RECOVER_MAX_DELAY_MS)
    }

    /**
     * Zero-copy needs a packed 16-bit layout (1:1 texel mapping for `texelFetch`),
     * an ES3 context (integer samplers are ESSL 3.00 only) and the native EGL import
     * library. Anything else keeps the CPU sampler.
     */
    fun checkEligible(
        pixelStride: Int,
        rowStride: Int,
        width: Int,
        glEs3: Boolean,
        nativeAvailable: Boolean,
        gpuDisabledForSession: Boolean
    ): Eligibility = when {
        gpuDisabledForSession -> Eligibility(false, "session-disabled")
        !nativeAvailable -> Eligibility(false, "native-unavailable")
        !glEs3 -> Eligibility(false, "es2")
        pixelStride != 2 -> Eligibility(false, "pixel-stride=$pixelStride")
        rowStride != width * 2 -> Eligibility(false, "row-stride=$rowStride")
        else -> Eligibility(true, "ok")
    }

    /**
     * Quad-local (dx, dy) per canonical output position, mirroring the CPU sampler:
     * output channel `c` reads sensor site `channels[c]` at `(channel % 2, channel / 2)`.
     * Returns 8 ints: dx0, dy0, dx1, dy1, dx2, dy2, dx3, dy3.
     */
    fun quadOffsets(channels: IntArray): IntArray {
        require(channels.size == 4)
        return IntArray(8) { i ->
            val channel = channels[i / 2]
            if (i % 2 == 0) channel % 2 else channel / 2
        }
    }

    /**
     * Quad-relative row (0/1) of the canonical Gr site: the lens-shading G-even
     * channel covers greens on even sensor rows, so the shader's G-even/G-odd
     * swap must test (quadRow + this) parity. RGGB/GRBG carry Gr on row 0,
     * GBRG/BGGR on row 1 (Gb always takes the other row).
     */
    fun lensGreenRow(channels: IntArray): Int {
        require(channels.size == 4)
        return channels[1] / 2
    }

    /** Per-frame preview smoothing time constant: 95% settled in ~540 ms. */
    const val PREVIEW_SMOOTH_TAU_MS = 180f

    /**
     * One exponential-approach step of [current] toward [target] over [dtMs].
     * Alpha derives from wall time so ramps hold constant speed across frame
     * rates; snaps exactly once within 1/256 so values settle, never asymptote.
     */
    fun smoothToward(current: Float, target: Float, dtMs: Long, tauMs: Float = PREVIEW_SMOOTH_TAU_MS): Float {
        if (current == target || tauMs <= 0f) return target
        if (dtMs <= 0L) return current
        val alpha = (1.0 - exp(-dtMs.toDouble() / tauMs.toDouble())).toFloat().coerceIn(0f, 1f)
        val next = current + (target - current) * alpha
        return if (kotlin.math.abs(target - next) < 1f / 256f) target else next
    }

    /**
     * Live scene-referred exposure for the JPEG VF preview: the same
     * [AdaptiveDevelopmentExposure] model the saved JPEG uses, sampled on a
     * coarse quad grid (≤32×32 quads × 4 sites) so a refresh costs well under
     * a millisecond on the camera thread. [ev100] is the preview frame's
     * capture EV100 (null when the result lacks it). Returns NaN when the
     * plane cannot cover the sampled quads; the caller then keeps the last EV.
     */
    fun estimatePreviewCorrectionEv(
        source: ByteBuffer, rowStride: Int, pixelStride: Int,
        left: Int, top: Int, width: Int, height: Int, step: Int,
        levels: FloatArray, white: Float,
        workspace: AdaptiveDevelopmentExposure.Workspace,
        lens: LensShadingModel? = null,
        pattern: BayerPattern? = null,
        sensorOriginX: Int = 0,
        sensorOriginY: Int = 0,
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        ev100: Double? = null,
        /** Receives the meter's scene EV100 (local tone mapping's night) in [0]. */
        sceneOut: DoubleArray? = null
    ): Double {
        require(left % 2 == 0 && top % 2 == 0 && step >= 2 && step % 2 == 0)
        require(width > 0 && height > 0 && levels.size == 4)
        // Quads tile left..left+width*step: positions are normalised to that
        // visited span (same frame the save path meters).
        val spanW = (width * step).toFloat()
        val spanH = (height * step).toFloat()
        // Bounds-check the last visited sample up front: a short plane yields NaN, never an over-read.
        val lastX = left + (width - 1) * step + 1
        val lastY = top + (height - 1) * step + 1
        if (lastX < 0 || lastY < 0) return Double.NaN
        val input = source.duplicate().order(ByteOrder.nativeOrder())
        val base = input.position()
        val shorts = if (pixelStride == 2 && rowStride % 2 == 0) input.asShortBuffer() else null
        val shortsPerRow = rowStride / 2
        if (shorts != null) {
            if (lastY.toLong() * shortsPerRow + lastX + 1 > shorts.capacity()) return Double.NaN
        } else if (lastY.toLong() * rowStride + lastX.toLong() * pixelStride + 2 > input.limit() - base) {
            return Double.NaN
        }
        val stride = maxOf(1, (maxOf(width, height) + PREVIEW_GRID - 1) / PREVIEW_GRID)
        val invRange = FloatArray(4) { i -> 1f / (white - levels[i]).coerceAtLeast(1f) }
        // Mirror the save path (analyzeRaw): the same per-site lens gain multiplies the sample.
        val applyLens = lens != null && pattern != null && !lens.alreadyApplied
        workspace.count = 0
        var y = 0
        while (y < height) {
            val quadTop = top + y * step
            var x = 0
            while (x < width) {
                val quadLeft = left + x * step
                for (dy in 0..1) for (dx in 0..1) {
                    val px = quadLeft + dx
                    val py = quadTop + dy
                    val code = if (shorts != null) shorts.get(py * shortsPerRow + px).toInt() and 0xffff
                    else input.getShort(base + py * rowStride + px * pixelStride).toInt() and 0xffff
                    // left/top/step are even, so sensor parity == quad-local parity.
                    var n = (code - levels[dy * 2 + dx]) * invRange[dy * 2 + dx]
                    if (applyLens) {
                        val sx = sensorOriginX + px
                        val sy = sensorOriginY + py
                        n *= lens.gainAt(sx, sy, pattern.colorAt(sx, sy))
                    }
                    workspace.add(n, (px - left + 0.5f) / spanW, (py - top + 0.5f) / spanH)
                }
                x += stride
            }
            y += stride
        }
        val result = AdaptiveDevelopmentExposure.analyzeSamples(
            workspace.values, workspace.xs, workspace.ys, workspace.count, tuning, ev100, workspace.logs
        )
        if (sceneOut != null && sceneOut.isNotEmpty()) sceneOut[0] = result.sceneEv100
        return result.correctionEv
    }

    /**
     * Shadow noise the saved photo will measure, for the viewfinder's local tone mapping
     * ([Ltm.quadNoise]): neighbouring Bayer quads of the user region (the VF frame itself is
     * subsampled). [luma] = luminance weights of camera R, G, B (camToAces folded with AP1 Y, WB
     * and exposure included). NaN when the plane cannot cover the region.
     */
    fun estimateLtmNoise(
        source: ByteBuffer, rowStride: Int, pixelStride: Int,
        left: Int, top: Int, width: Int, height: Int, step: Int,
        levels: FloatArray, white: Float, channels: IntArray, luma: FloatArray
    ): Float {
        if (pixelStride != 2 || rowStride % 2 != 0 || left % 2 != 0 || top % 2 != 0) return Float.NaN
        val quadsW = width * step / 2
        val quadsH = height * step / 2
        val input = source.duplicate().order(ByteOrder.nativeOrder())
        val shorts = input.asShortBuffer()
        val perRow = rowStride / 2
        if ((top + 2L * quadsH - 1) * perRow + left + 2L * quadsW > shorts.capacity()) return Float.NaN
        val inv = FloatArray(4) { 1f / (white - levels[it]).coerceAtLeast(1f) }
        fun site(x: Int, y: Int, s: Int): Float {
            val code = shorts.get((y + (s shr 1)) * perRow + x + (s and 1)).toInt() and 0xffff
            return ((code - levels[s]) * inv[s]).coerceIn(0f, 1f)
        }
        return Ltm.quadNoise(quadsW, quadsH, cellsX = 16, cellsY = 12) { qx, qy ->
            val x = left + 2 * qx
            val y = top + 2 * qy
            luma[0] * site(x, y, channels[0]) +
                luma[1] * 0.5f * (site(x, y, channels[1]) + site(x, y, channels[2])) +
                luma[2] * site(x, y, channels[3])
        }
    }

    /** GLSL twin of the record grade (`vf_gradeyuv.comp` gradeTexel), for the idle video viewfinder. */
    private const val VIDEO_GRADE =
        "vec3 vfVideo(vec3 v) {" +
            " const vec3 W = vec3(0.2126, 0.7152, 0.0722);" +
            " v = vec3(dot(v, W)) + (v - vec3(dot(v, W))) * u_video.x;" +
            " if (u_video.y != 0.0) { float l = dot(v, W); float mx = max(v.r, max(v.g, v.b));" +
            "  float s = clamp((mx - min(v.r, min(v.g, v.b))) / max(mx, 1e-4), 0.0, 1.0);" +
            "  v = vec3(l) + (v - vec3(l)) * max(1.0 + u_video.y * (1.0 - s), 0.0); }" +
            " float l = dot(v, W);" +
            " if (u_videoTone != vec3(0.0) && l > 1e-5 && l < 1.0) {" +
            "  float y = pow(l, 1.0 / 2.2); float iy = 1.0 - y;" +
            "  float k = y * iy * (u_videoTone.x * iy * iy + u_videoTone.y * y * y + u_videoTone.z * (y - 0.5));" +
            "  v *= pow(clamp(y + k, 0.0, 1.0), 2.2) / l; }" +
            " int mode = int(u_video.z + 0.5);" +
            " if (mode == 3) {" +
            "  v = vec3(dot(v, vec3(0.59719, 0.35458, 0.04823)), dot(v, vec3(0.07600, 0.90834, 0.01566))," +
            "   dot(v, vec3(0.02840, 0.13383, 0.83777)));" +
            "  v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);" +
            "  v = clamp(vec3(dot(v, vec3(1.60475, -0.53108, -0.07367)), dot(v, vec3(-0.10208, 1.10813, -0.00605))," +
            "   dot(v, vec3(-0.00327, -0.07276, 1.07602))), 0.0, 1.0);" +
            "  return pow(v, vec3(1.0 / 2.4)); }" +
            " if (mode == 1) {" +
            "  v = vec3(dot(v, vec3(0.6456794776, 0.2591145470, 0.0952059754))," +
            "   dot(v, vec3(0.0875299915, 0.7596995626, 0.1527704459))," +
            "   dot(v, vec3(0.0369574199, 0.1292809048, 0.8337616753)));" +
            "  vec3 hi = (420.0 + log2(max(v + 0.01, vec3(1e-6)) / 0.19) * 0.30102999566 * 261.5) / 1023.0;" +
            "  float cut = 420.0 + log2((0.01125 + 0.01) / 0.19) * 0.30102999566 * 261.5;" +
            "  vec3 lo = (95.0 + v * (cut - 95.0) / 0.01125) / 1023.0;" +
            "  return mix(lo, hi, step(vec3(0.01125), v)); }" +
            " if (mode == 2) {" +
            "  v = clamp(vec3(dot(v, vec3(0.6274040, 0.3292820, 0.0433136))," +
            "   dot(v, vec3(0.0690970, 0.9195400, 0.0113612))," +
            "   dot(v, vec3(0.0163916, 0.0880132, 0.8955950))), 0.0, 1.0);" +
            "  vec3 hi = clamp(0.17883277 * log(max(12.0 * v - 0.28466892, vec3(1e-6))) + 0.55991073, 0.0, 1.0);" +
            "  return mix(sqrt(3.0 * v), hi, step(vec3(1.0 / 12.0), v)); }" +
            " v = clamp(v, 0.0, 1.0);" +
            " return mix(4.5 * v, 1.099 * pow(v, vec3(0.45)) - 0.099, step(vec3(0.018), v)); }"

    // Shared helpers + tonemap tail. Both fragment shaders are composed from these
    // pieces so the CPU and GPU paths can never drift apart. The tail takes the
    // already-fetched lens-corrected normalized superpixel `b` (UN-gained camera RGB;
    // the RAW branch applies `gains`, the JPEG branch folds WB into `u_camToAces`)
    // and the framebuffer out-variable name. The JPEG tone pipeline itself lives in
    // the baked [VfToneLut] (stills CPU twin), not in per-pixel GLSL.
    private const val TONEMAP_HELPERS =
            "VFHP float ign(VFHP vec2 p, VFHP float ch) { return fract(52.9829189 *" +
            " fract(dot(p + ch * 16.0 + 5.588238, vec2(0.06711056, 0.00583715)))); }"

    // JPEG preview: everything after the camera matrix (tone balance, mapper, gamut, OETF) is
    // the baked [VfToneLut]; only per-frame values stay uniforms.
    private const val AGX_UNIFORMS =
        "uniform int u_jpeg; uniform float u_exposureEv;" +
            "uniform mat3 u_camToAces; uniform vec3 u_cameraWhite; uniform float u_hl;" +
            // u_jpeg == 3, Encoded Video: saturation, vibrance, profile wire id; applyTone's vec3.
            "uniform vec4 u_video; uniform vec3 u_videoTone;"

    /** Local tone mapping in the ES3 programs ([GlesLtm.APPLY_GLSL]); u_ltm 0 = off. */
    private val LTM_ES3 = "#define VF_LTM\nuniform int u_ltm;\n" + GlesLtm.APPLY_GLSL + "\n"

    /** RAW VF brightness lift: the linear Reinhard preview meters ~1 EV dark, so the
     * shared tail applies +1 EV (×2.0) in RAW mode only. JPEG/AgX keeps its own
     * adaptive preview EV and is untouched. */
    const val RAW_VF_EV_GAIN = 2.0f

    /**
     * Cheap preview of the photo's highlight recovery ([HighlightNet]): the same rule per pixel, but a clipped channel gets the level of
     * the surviving ones as if the light were neutral, so no network, no extra pass and no extra texture. [r]: camera RGB over the
     * white point, [code]: sensor value, 1 = clip.
     */
    private const val HIGHLIGHT_PREVIEW =
        "vec3 vfHl(vec3 r, vec3 code) {" +
            " vec3 m = smoothstep(vec3(0.97), vec3(0.987), code); vec3 s = vec3(1.0) - m;" +
            " vec3 z = (s.yxx * r.yxx + s.zzy * r.zzy) / (s.yxx + s.zzy + vec3(1e-4));" +
            " vec3 t = vec3(1.0) - (vec3(1.0) - s.yxx) * (vec3(1.0) - s.zzy);" +
            " return r + m * max(mix(vec3(max(r.x, max(r.y, r.z))), z, t) - r, vec3(0.0)); }"

    private const val TONEMAP_TAIL_TEMPLATE =
        " VFHP vec3 enc;" +
            " if (u_jpeg == 0 || u_jpeg == 3) { vec4 bg = b * gains;" +
            // Clipped highlights -> white, not pink: near sensor clip, converge on the
            // WB'd neutral (min gain on every channel) before the CCM. Pre-shade
            // sensor value (bc): clip is sensor saturation, not shaded corners.
            "  vec3 c3 = vec3(bc.r, (bc.g + bc.b) * 0.5, bc.a);" +
            "  vec3 g3 = vec3(gains.r, (gains.g + gains.b) * 0.5, gains.a);" +
            "  vec3 hB = smoothstep(vec3(0.70), vec3(0.99), c3);" +
            "  vec3 wbc = mix(vec3(bg.r, (bg.g + bg.b) * 0.5, bg.a), vec3(min(g3.r, min(g3.g, g3.b)))," +
            "   max(hB.r, max(hB.g, hB.b)));" +
            "  if (u_hl > 0.5 && u_jpeg == 0) wbc = vfHl(vec3(bg.r, (bg.g + bg.b) * 0.5, bg.a), c3);" +
            "  vec3 rgb = color * wbc;" +
            "  if (u_jpeg == 3) enc = vfVideo(rgb * exp2(u_exposureEv));" +
            "  else {" +
            "   rgb = max(rgb, vec3(0.0)) * 2.0;" +
            "   rgb = rgb / (vec3(1.0) + rgb);" +
            "   enc = pow(rgb, vec3(1.0 / 2.2));" +
            "  }" +
            " } else {" +
            // Preview the saved color pipeline after exposure and highlight neutralization.
            "  vec3 cam = max(vec3(b.r, (b.g + b.b) * 0.5, b.a), vec3(0.0));" +
            "  vec3 whiteB = smoothstep(vec3(0.70), vec3(0.99), cam);" +
            "  float whiteBlend = max(whiteB.r, max(whiteB.g, whiteB.b));" +
            "  if (u_hl > 0.5) cam = vfHl(cam / u_cameraWhite, vec3(bc.r, (bc.g + bc.b) * 0.5, bc.a)) * u_cameraWhite;" +
            "  else cam = mix(cam, u_cameraWhite, whiteBlend);" +
            "  cam *= exp2(u_exposureEv);" +
            "  VFHP vec3 sceneAces = u_camToAces * cam;" +
            // Local tone mapping (ES3): u_jpeg 2 = scene-linear pre-pass for the LTM grid.
            "\n#ifdef VF_LTM\n" +
            "  if (u_jpeg == 2) { @OUT@ = vec4(sceneAces, 1.0); return; }" +
            "  if (u_ltm != 0) sceneAces *= exp2(ltm_gain(tex, sceneAces));" +
            "\n#endif\n" +
            "  enc = vfToneLut(sceneAces);" +
            " }" +
            " enc = photoCube(enc);" +
            " VFHP float d0 = ign(gl_FragCoord.xy, 0.0);" +
            " VFHP float d1 = ign(gl_FragCoord.xy, 1.0);" +
            " VFHP float d2 = ign(gl_FragCoord.xy, 2.0);" +
            " @OUT@ = vec4(enc.r + (d0 - 0.5) / 255.0, enc.g + (d1 - 0.5) / 255.0," +
            " enc.b + (d2 - 0.5) / 255.0, 1.0); }"

    // Zero-copy hardware-accelerated lens-shading (vignetting) correction.
    // The HAL's STATISTICS_LENS_SHADING_CORRECTION_MAP is packed once per map
    // change into a single tiny RGBA16F texture (R, G-even, G-odd, B in Camera2
    // order, Mali-friendly: 8 bytes/texel vs 16 for RGBA32F, one hardware-filtered
    // fetch per display texel). The GPU fixed-function sampler does the bilinear
    // interpolation (LINEAR + CLAMP_TO_EDGE); the shader only remaps the sensor
    // quad to the lens-map UV and swaps the green parity on odd rows. One fetch
    // per display texel at the quad origin: the map is ~17x13 over the full
    // sensor, so intra-quad variation is negligible. u_applyLens == 0 keeps the
    // identity path (map missing or HAL already applied shading). Quad geometry
    // (u_quadBase/u_frameSize/u_step) is in sensor coordinates; u_lensActive is
    // SENSOR_INFO_ACTIVE_ARRAY_SIZE.
    private const val LENS_UNIFORMS_COMMON =
        "uniform VFHP sampler2D u_lens; uniform VFHP ivec2 u_lensSize; uniform VFHP ivec4 u_lensActive;" +
            "uniform int u_applyLens; uniform VFHP ivec2 u_quadBase; uniform VFHP ivec2 u_frameSize;" +
            "uniform int u_step; uniform int u_lensGreenRow;"

    // ESSL 1.00 variant: single hardware-filtered texture2D fetch. No texelFetch
    // and no integer bitwise ops, so parity uses highp mod(). FP16 rounds
    // 2049 to 2048, selecting G-even for an odd row. ESSL 1.00 also has no
    // integer max/min overloads, so the active-array clamp stays in float.
    private const val LENS_GAIN_ES1 =
        "vec4 vfLensGain(VFHP vec2 t) {" +
            " if (u_applyLens == 0) return vec4(1.0);" +
            " VFHP ivec2 ij = ivec2(floor(t * vec2(float(u_frameSize.x), float(u_frameSize.y))));" +
            " VFHP ivec2 q = u_quadBase + ij * u_step;" +
            " VFHP float aw = max(float(u_lensActive.z - u_lensActive.x - 1), 1.0);" +
            " VFHP float ah = max(float(u_lensActive.w - u_lensActive.y - 1), 1.0);" +
            " VFHP vec2 nuv = clamp(vec2((float(q.x - u_lensActive.x)) / aw," +
            " (float(q.y - u_lensActive.y)) / ah), 0.0, 1.0);" +
            " VFHP vec2 sz = vec2(float(u_lensSize.x), float(u_lensSize.y));" +
            " VFHP vec2 uv = (nuv * (sz - vec2(1.0)) + vec2(0.5)) / sz;" +
            " vec4 g = texture2D(u_lens, uv);" +
            " VFHP float greenRow = float(q.y);" +
            " if (mod(greenRow + float(u_lensGreenRow), 2.0) != 0.0) g = vec4(g.r, g.b, g.g, g.a);" +
            " return g; }"

    // ESSL 3.00 variant: single hardware-filtered texture() fetch. Integer
    // bitwise ops are available here (unavailable in ESSL 1.00). Float math
    // uses highp for sensor geometry: mediump loses odd rows above 2048
    // and can move floor() across a quad boundary. Gains, sampler results and tonemapping retain highp precision.
    private const val LENS_GAIN_ES3 =
        "vec4 vfLensGain(VFHP vec2 t) {" +
            " if (u_applyLens == 0) return vec4(1.0);" +
            " VFHP ivec2 ij = ivec2(floor(t * vec2(u_frameSize)));" +
            " VFHP ivec2 q = u_quadBase + ij * u_step;" +
            " VFHP float aw = float(max(u_lensActive.z - u_lensActive.x - 1, 1));" +
            " VFHP float ah = float(max(u_lensActive.w - u_lensActive.y - 1, 1));" +
            " VFHP vec2 nuv = clamp(vec2(float(q.x - u_lensActive.x) / aw," +
            " float(q.y - u_lensActive.y) / ah), 0.0, 1.0);" +
            " VFHP vec2 sz = vec2(u_lensSize);" +
            " VFHP vec2 uv = (nuv * (sz - vec2(1.0)) + vec2(0.5)) / sz;" +
            " vec4 g = texture(u_lens, uv);" +
            " if (((q.y + u_lensGreenRow) & 1) != 0) g = vec4(g.r, g.b, g.g, g.a);" +
            " return g; }"

    // IEEE-754 float -> half-float bits for the RGBA16F lens pack. Branch-free
    // exponent rebias with NaN/Inf saturation; subnormals flush to zero (lens
    // gains are >= 1.0, so the preview path never exercises them).
    fun floatToHalfBits(value: Float): Short {
        val bits = value.toRawBits()
        val sign = (bits ushr 16) and 0x8000
        val exp = ((bits ushr 23) and 0xff) - 112
        val mantissa = bits and 0x7fffff
        return when {
            exp >= 31 -> (sign or 0x7bff).toShort() // Inf/overflow -> max half
            exp <= 0 -> sign.toShort() // subnormal/underflow -> signed zero
            else -> (sign or (exp shl 10) or (mantissa ushr 13)).toShort()
        }
    }

    fun halfBitsToFloat(bits: Short): Float {
        val u = bits.toInt() and 0xffff
        val sign = (u and 0x8000) shl 16
        val exp = (u ushr 10) and 0x1f
        val mantissa = u and 0x3ff
        val fbits = when (exp) {
            0 -> sign // zero/subnormal -> signed zero (preview-adequate)
            31 -> sign or 0x7f800000 or (mantissa shl 13) // Inf/NaN
            else -> sign or ((exp + 112) shl 23) or (mantissa shl 13)
        }
        return Float.fromBits(fbits)
    }

    /** Pack Camera2-order lens gains (rows*cols*4 floats) into RGBA16F half bits. */
    fun packLensHalf(gains: FloatArray): ShortArray =
        ShortArray(gains.size) { floatToHalfBits(gains[it]) }

    /**
     * Identity key for a lens-shading map: size mixed with content hash. The HAL
     * map is static per session, so the VF uploads (and the camera thread
     * re-snapshots) only when this key changes — never per frame.
     */
    fun lensContentKey(cols: Int, rows: Int, gains: FloatArray): Long =
        (cols.toLong() shl 56) xor (rows.toLong() shl 48) xor
            (gains.contentHashCode().toLong() and 0xffff_ffffL)

    /**
     * Lens-map re-snapshot cadence. The HAL map is static per session, so once
     * a snapshot is cached the camera thread skips the gain-copy + content
     * hash (30 allocs/sec of GC churn) and re-verifies at 1 Hz. No cache or a
     * characteristics change (lens switch) always rechecks immediately, so a
     * late-appearing map is picked up on the next frame, never after a delay.
     */
    const val LENS_RECHECK_MS = 1000L

    fun shouldRecheckLensMap(
        nowMs: Long,
        lastMs: Long,
        sameCharacteristics: Boolean,
        hasCached: Boolean,
        intervalMs: Long = LENS_RECHECK_MS
    ): Boolean {
        if (!hasCached) return true
        if (!sameCharacteristics) return true
        return nowMs - lastMs >= intervalMs
    }

    /**
     * ESSL 1.00 fragment shader for the CPU/Vulkan RGBA16F path. Color math,
     * sampled values, geometry and dither use highp where available. Lens correction is disabled on the ES2 fallback.
     */
    fun cpuFragmentShader(es3: Boolean = false): String = if (es3) {
        "#version 300 es\n#define VFHP highp\nprecision highp float;\n" +
            "in highp vec2 tex; out vec4 fragColor; uniform highp sampler2D raw; uniform vec4 gains; uniform mat3 color;" +
            AGX_UNIFORMS + LENS_UNIFORMS_COMMON + TONEMAP_HELPERS + HIGHLIGHT_PREVIEW + VIDEO_GRADE +
            "\n#define VF_TEX texture\n" + VfToneLut.glsl + "\n" + PhotoLutGl.glsl + "\n" + LTM_ES3 +
            LENS_GAIN_ES3 +
            "void main() { vec4 b = texture(raw, tex); vec4 bc = b; b *= vfLensGain(tex);" +
            TONEMAP_TAIL_TEMPLATE.replace("@OUT@", "fragColor")
    } else {
        "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n" +
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\n#define VFHP highp\n#else\n#define VFHP mediump\n#endif\n" +
            "varying VFHP vec2 tex; uniform VFHP sampler2D raw; uniform vec4 gains; uniform mat3 color;" +
            AGX_UNIFORMS +
            LENS_UNIFORMS_COMMON +
            TONEMAP_HELPERS + HIGHLIGHT_PREVIEW + VIDEO_GRADE + "\n#define VF_TEX texture2D\n" + VfToneLut.glsl + "\n" +
            "vec3 photoCube(vec3 encoded) { return encoded; }\n" + LENS_GAIN_ES1 +
            "void main() { vec4 b = texture2D(raw, tex); vec4 bc = b; b *= vfLensGain(tex);" +
            TONEMAP_TAIL_TEMPLATE.replace("@OUT@", "gl_FragColor")
    }

    /** ESSL 3.00 vertex shader for the GPU path (highp varyings for exact quad math). */
    fun gpuVertexShader(es31: Boolean = false): String =
        "#version ${if (es31) 310 else 300} es\n" +
            "in vec2 position; in vec2 uv; out highp vec2 tex;" +
            "void main(){ tex = uv; gl_Position = vec4(position, 0., 1.); }"

    /**
     * ESSL 3.00 fragment shader for the zero-copy path. Each display texel fetches its
     * Bayer quad from the imported `R16UI` texture with the same channel mapping and
     * Q6 black/white calibration as [VfCpuNeon.copy], preserving the sensor
     * fraction through shading and the shared highp tonemap. Only final display
     * conversion is quantized to dithered 8-bit.
     *
     * [fromBuffer] (ESSL 3.10): the camera's rows as a storage buffer instead (RAW16 or packed RAW10), for
     * drivers that cannot make a texture of them. It reads one sample per pixel, so the viewport must have
     * exactly [VfQuadGeometry]'s size; blending four would cost four times the memory work.
     */
    fun gpuFragmentShader(fromBuffer: Boolean = false): String =
        "#version ${if (fromBuffer) 310 else 300} es\n" +
            "#define VFHP highp\n" +
            "precision highp float; precision highp int; precision highp sampler2D;" +
            (if (fromBuffer) RAW_BUFFER else "uniform highp usampler2D u_bayer;") +
            "uniform VFHP ivec2 u_quadBase; uniform VFHP ivec2 u_frameSize; uniform int u_step;" +
            "uniform ivec4 u_chans; uniform highp ivec4 u_blackQ; uniform highp ivec4 u_denQ;" +
            "uniform highp sampler2D u_lens; uniform VFHP ivec2 u_lensSize; uniform VFHP ivec4 u_lensActive;" +
            "uniform int u_applyLens; uniform int u_lensGreenRow;" +
            "uniform vec4 gains; uniform mat3 color;" +
            AGX_UNIFORMS +
            "in highp vec2 tex; out vec4 fragColor;" +
            TONEMAP_HELPERS + HIGHLIGHT_PREVIEW + VIDEO_GRADE + "\n#define VF_TEX texture\n" + VfToneLut.glsl + "\n" + PhotoLutGl.glsl + "\n" + LTM_ES3 +
            LENS_GAIN_ES3 +
            (if (fromBuffer) RAW_BUFFER_MAIN else RAW_TEXTURE_MAIN) +
            " highp vec4 bf = n;" +
            " vec4 b = vec4(bf); vec4 bc = b;" +
            " b *= vfLensGain(tex);" +
            TONEMAP_TAIL_TEMPLATE.replace("@OUT@", "fragColor")

    fun isAdreno(renderer: String?): Boolean = renderer?.contains("Adreno", ignoreCase = true) == true

    /**
     * Test builds (-PvfCheck) only: camera-memory routes no phone has proven yet. A driver that crashes or hangs
     * in one cannot be caught, so releases stay on the older routes until a real run clears them.
     */
    val UNPROVEN_ROUTES = BuildConfig.APPLICATION_ID.endsWith(".vfcheck")

    /** GPUs whose one-pass viewfinder ran on a real phone: Adreno 750, 830 and 840, Mali-G615 and G715. */
    private val ONE_PASS_PROVEN = Regex("Adreno.* (750|830|840)\\b|Mali-G[67]15\\b", RegexOption.IGNORE_CASE)

    /** Making a texture of a RAW buffer aborts the app inside eglCreateImageKHR on Pixel 11 (PowerVR under ANGLE, 2026-12-24). */
    fun rawTextureSafe(renderer: String?): Boolean =
        renderer != null && !renderer.contains("PowerVR", ignoreCase = true) && !renderer.contains("ANGLE", ignoreCase = true)

    /**
     * PowerVR (Pixel 10, driver 25.1) crashes inside glDrawArrays on the first storage buffer draw, and reads
     * RAW16 textures wrong (Test Lab, 2026-12-23). GLES through ANGLE, on any GPU, crashes on camera memory as a
     * storage buffer (Galaxy S24 Exynos, Pixel 11; 2026-12-24); its name can hold a proven GPU's.
     * A crash cannot be caught, so the trial must not run there.
     */
    fun onePassSafe(renderer: String?, unproven: Boolean = UNPROVEN_ROUTES): Boolean =
        rawTextureSafe(renderer) && renderer != null &&
            (unproven || ONE_PASS_PROVEN.containsMatchIn(renderer))

    /** The camera's rows, 64 bits at a time (one load covers two RAW16 quads of a row). u_pitch: samples per row (RAW16), bytes per row (RAW10). */
    private const val RAW_BUFFER =
        "layout(std430, binding = ${VfEglImport.RAW_BINDING}) readonly buffer RawRows { highp uvec2 rows[]; };" +
            "uniform highp int u_pitch; uniform int u_raw10; uniform int u_pairs;"

    // Same samples and levels as vf_superpixel_linear / _raw10. u_pairs: mean of two neighbouring quads.
    private const val RAW_BUFFER_MAIN =
        // The two sites of one quad row at even x, on the Q6 scale.
        "highp uvec2 vfRow(highp int y, highp int x) {" +
            " if (u_raw10 != 0) {" +
            "  highp uint at = uint(y * u_pitch + (x >> 2) * 5); highp uint s = (at & 3u) * 8u;" +
            "  highp uvec2 d = rows[at >> 3u]; highp uint w0 = d.x; highp uint w1 = d.y;" +
            "  if ((at & 4u) != 0u) { w0 = d.y; w1 = rows[(at >> 3u) + 1u].x; }" +
            "  highp uint hi = s == 0u ? w0 : (w0 >> s) | (w1 << (32u - s)); highp uint lo = w1 >> s;" +
            "  highp uvec4 v = (((uvec4(hi) >> uvec4(0u, 8u, 16u, 24u)) & 255u) << 2u) | ((uvec4(lo) >> uvec4(0u, 2u, 4u, 6u)) & 3u);" +
            "  return u_pairs != 0 ? (v.xy + v.zw) * 32u : ((x & 2) == 0 ? v.xy : v.zw) * 64u; }" +
            " highp int at = y * u_pitch + x; highp uvec2 d = rows[at >> 2];" +
            " highp uvec2 a = uvec2(d.x & 65535u, d.x >> 16u); highp uvec2 b = uvec2(d.y & 65535u, d.y >> 16u);" +
            " return u_pairs != 0 ? (a + b) * 32u : ((at & 2) == 0 ? a : b) * 64u; }" +
            "void main() { highp ivec2 q = u_quadBase + clamp(ivec2(floor(tex * vec2(u_frameSize))), ivec2(0), u_frameSize - 1) * u_step;" +
            " highp ivec4 num = ivec4(uvec4(vfRow(q.y, q.x), vfRow(q.y + 1, q.x))) - u_blackQ;" +
            " highp vec4 n = clamp(vec4(num) / vec4(u_denQ), 0.0, 1.0);" +
            // The red site tells the column and row flips of all four Bayer layouts.
            " if ((u_chans.x & 1) != 0) n = n.yxwz; if ((u_chans.x & 2) != 0) n = n.zwxy;"

    /** [GlesRawPlane]: the normalized quads alone, one per texel. */
    fun rawPlaneFragmentShader(): String =
        "#version 310 es\nprecision highp float; precision highp int;" + RAW_BUFFER +
            "uniform highp ivec2 u_quadBase; uniform highp ivec2 u_frameSize; uniform int u_step;" +
            "uniform ivec4 u_chans; uniform highp ivec4 u_blackQ; uniform highp ivec4 u_denQ;" +
            "in highp vec2 tex; layout(location = 0) out highp vec4 plane;" + RAW_BUFFER_MAIN + " plane = n; }"

    private const val RAW_TEXTURE_MAIN =
            // Runtime-specialized unpack: black/white for the exact RAW bit depth
            // (10/12/16-bit sensor modes all present as unpacked 16-bit codes) are
            // baked into Q6 ints on the CPU ([VfLevels]), so the shader is a single
            // straight-line fetch + integer MAD with dynamic uniform indexing and
            // no per-channel branches. All intermediates fit highp int (32-bit).
            "highp float vfFetchLinear(highp ivec2 q, int ch) {" +
            " highp ivec2 p = q + ivec2(ch & 1, (ch >> 1) & 1);" +
            // Mean of two quads on the same rule as the Vulkan shaders (samplesPairs).
            " highp int code = int(texelFetch(u_bayer, p, 0).r);" +
            " code = ((u_quadBase.x | u_step) & 3) == 0 ? (code + int(texelFetch(u_bayer, p + ivec2(2, 0), 0).r)) * 32 : code * 64;" +
            " highp int bq = u_blackQ[ch];" +
            " highp int dq = u_denQ[ch];" +
            " highp int num = code - bq;" +
            " if (num <= 0) return 0.0;" +
            " if (num >= dq) return 1.0;" +
            " return float(num) / float(dq); }" +
            "highp vec4 vfQuad(highp ivec2 at) {" +
            " highp ivec2 q = u_quadBase + clamp(at, ivec2(0), u_frameSize - 1) * u_step;" +
            " return vec4(vfFetchLinear(q, u_chans.x), vfFetchLinear(q, u_chans.y)," +
            " vfFetchLinear(q, u_chans.z), vfFetchLinear(q, u_chans.w)); }" +
            // Between the four nearest samples, as the two-pass path's texture filter does.
            "void main() { highp vec2 at = tex * vec2(u_frameSize) - 0.5;" +
            " highp ivec2 q0 = ivec2(floor(at)); highp vec2 f = at - vec2(q0);" +
            " highp vec4 n = mix(mix(vfQuad(q0), vfQuad(q0 + ivec2(1, 0)), f.x)," +
            " mix(vfQuad(q0 + ivec2(0, 1)), vfQuad(q0 + ivec2(1, 1)), f.x), f.y);"
}
