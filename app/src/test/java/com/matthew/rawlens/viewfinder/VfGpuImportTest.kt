// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class VfGpuImportTest {
    @Test fun `packed 16-bit layout with ES3 and native lib is eligible`() {
        val result = VfGpuImport.checkEligible(
            pixelStride = 2, rowStride = 8160, width = 4080,
            glEs3 = true, nativeAvailable = true, gpuDisabledForSession = false
        )
        assertTrue(result.reason, result.eligible)
    }

    @Test fun `eligibility rejects every non-importable configuration`() {
        fun check(pixelStride: Int = 2, rowStride: Int = 8160, glEs3: Boolean = true,
                  native: Boolean = true, disabled: Boolean = false) =
            VfGpuImport.checkEligible(pixelStride, rowStride, 4080, glEs3, native, disabled)
        assertFalse(check(pixelStride = 1).eligible)
        assertFalse(check(pixelStride = 4).eligible)
        assertFalse(check(rowStride = 8162).eligible)
        assertFalse(check(rowStride = 8000).eligible)
        assertFalse(check(glEs3 = false).eligible)
        assertFalse(check(native = false).eligible)
        assertFalse(check(disabled = true).eligible)
    }

    @Test fun `quad offsets match the CPU sampler channel mapping for all CFA patterns`() {
        for (cfa in 0..3) {
            val channels = RawPreviewGeometry.channels(cfa)
            val offsets = VfGpuImport.quadOffsets(channels)
            assertEquals(8, offsets.size)
            for (c in 0..3) {
                // Same derivation as VfCpuNeon: site (channel % 2, channel / 2).
                assertEquals(channels[c] % 2, offsets[c * 2])
                assertEquals(channels[c] / 2, offsets[c * 2 + 1])
            }
        }
        // RGGB canonical order pins the exact sequence.
        assertArrayEquals(
            intArrayOf(0, 0, 1, 0, 0, 1, 1, 1),
            VfGpuImport.quadOffsets(intArrayOf(0, 1, 2, 3))
        )
    }

    @Test fun `CPU shader stays ESSL 1 point 00 sampling the RGBA texture`() {
        val shader = VfGpuImport.cpuFragmentShader()
        assertFalse(shader.contains("#version"))
        assertTrue(shader.contains("texture2D(raw, tex)"))
        assertTrue(shader.contains("gl_FragColor"))
    }

    @Test fun `GPU shader is ESSL 3 with Q6 levels and high precision linear fetch`() {
        val shader = VfGpuImport.gpuFragmentShader()
        assertTrue(shader.startsWith("#version 300 es"))
        assertTrue(shader.contains("usampler2D u_bayer"))
        assertTrue(shader.contains("texelFetch(u_bayer"))
        assertTrue(shader.contains("in highp vec2 tex"))
        assertTrue(shader.contains("uniform highp ivec4 u_blackQ"))
        assertTrue(shader.contains("uniform highp ivec4 u_denQ"))
        assertTrue(shader.contains("vfFetchLinear"))
        assertTrue(shader.contains("precision highp float"))
        assertFalse(shader.contains("uniform highp vec4 u_black"))
        assertFalse(shader.contains("uniform highp vec4 u_invRange"))
        assertTrue(shader.contains("out vec4 fragColor"))
        assertFalse(shader.contains("gl_FragColor"))
        // The shared ACES 2 GLSL keeps a texture2D branch behind `#if __VERSION__ >= 300 ... #else` for ES 2.
        assertFalse(shader.replace(Aces2DisplayTransform.glsl, "").contains("texture2D"))
    }

    @Test fun `the comparison can switch pair averaging off on both camera memory routes`() {
        for (fromBuffer in listOf(false, true)) {
            val shader = VfGpuImport.gpuFragmentShader(fromBuffer)
            assertTrue(shader.contains("uniform int u_pairs;"))
            assertTrue(shader.contains("u_pairs != 0 ?"))
            assertFalse(shader.contains("(u_quadBase.x | u_step) & 3"))
        }
    }

    @Test fun `both shaders keep color processing high precision with final dither`() {
        // fp16-class ALU for the whole tail; only the IGN hash keeps highp
        // (VFHP), where mediump intermediates would coarsen into banding.
        for (shader in listOf(VfGpuImport.cpuFragmentShader(), VfGpuImport.gpuFragmentShader())) {
            assertTrue(shader.contains("precision highp float"))
            assertTrue(shader.contains("VFHP float ign(VFHP vec2"))
            assertTrue(shader.contains("VFHP float d0 = ign(gl_FragCoord.xy, 0.0)"))
        }
        assertTrue(VfGpuImport.cpuFragmentShader().contains("#define VFHP mediump"))
        assertTrue(VfGpuImport.gpuFragmentShader().contains("#define VFHP highp"))
    }

    @Test fun `both shaders declare the lens green-row uniform they use`() {
        // The ESSL3 lens-gain block reads u_lensGreenRow; the GPU shader once
        // omitted its declaration, failing compile on every startup (Mali:
        // "Undeclared variable 'u_lensGreenRow'") and silently killing the
        // EGL-direct fallback tier.
        assertTrue(VfGpuImport.cpuFragmentShader().contains("uniform int u_lensGreenRow"))
        assertTrue(VfGpuImport.gpuFragmentShader().contains("uniform int u_lensGreenRow"))
    }

    @Test fun `both shaders share the same WYSIWYG tonemap body`() {
        val cpu = VfGpuImport.cpuFragmentShader()
        val gpu = VfGpuImport.gpuFragmentShader()
        for (marker in listOf(
            "u_jpeg", "u_exposureEv", "u_toneLut", "sceneAces = u_camToAces * cam", "vfToneLut(sceneAces)",
            "(b.g + b.b) * 0.5"
        )) {
            assertTrue("CPU missing $marker", cpu.contains(marker))
            assertTrue("GPU missing $marker", gpu.contains(marker))
        }
    }

    @Test fun `JPEG tail applies preview exposure before the baked tone LUT`() {
        for (tail in listOf(VfGpuImport.cpuFragmentShader(), VfGpuImport.gpuFragmentShader())) {
            val evIndex = tail.indexOf("cam *= exp2(u_exposureEv)")
            assertTrue("tail must scale scene-linear rgb by the preview EV", evIndex >= 0)
            val lutIndex = tail.indexOf("vfToneLut(sceneAces)")
            assertTrue("tail must look up the baked stills tone pipeline", lutIndex >= 0)
            assertTrue("exposure must apply before the LUT", evIndex < lutIndex)
        }
    }

    @Test fun `local tone mapping sits between exposure and the tone LUT, ES3 only`() {
        for (tail in listOf(VfGpuImport.cpuFragmentShader(es3 = true), VfGpuImport.gpuFragmentShader())) {
            assertTrue(tail.contains("#define VF_LTM"))
            val ev = tail.indexOf("cam *= exp2(u_exposureEv)")
            val gain = tail.indexOf("sceneAces *= exp2(ltm_gain(tex, sceneAces))")
            val lut = tail.indexOf("vfToneLut(sceneAces)")
            assertTrue(ev in 0 until gain && gain < lut)
        }
        // ESSL 1.00 has no texelFetch: the ES2 program compiles the branch out.
        assertFalse(VfGpuImport.cpuFragmentShader(es3 = false).contains("#define VF_LTM"))
    }

    @Test fun `per-pixel tone mapping is gone from the VF shaders`() {
        // The VF must stay cheap: no mapper code runs per display pixel (it is baked).
        for (shader in listOf(VfGpuImport.cpuFragmentShader(), VfGpuImport.gpuFragmentShader())) {
            for (heavy in listOf("agxSigmoid", "dt_sigmoid", "aces2_output", "odrt(", "camera_tone_balance", "u_tone_look"))
                assertFalse("VF shader still contains $heavy", shader.contains(heavy))
        }
        assertTrue(VfGpuImport.cpuFragmentShader().contains("#define VF_TEX texture2D"))
        assertTrue(VfGpuImport.gpuFragmentShader().contains("#define VF_TEX texture\n"))
    }

    @Test fun `GPU vertex shader is ESSL 3 passing through UVs`() {
        val shader = VfGpuImport.gpuVertexShader()
        assertTrue(shader.startsWith("#version 300 es"))
        assertTrue(shader.contains("tex = uv"))
    }

    @Test fun `ESSL 1 lens clamp avoids integer max overload`() {
        // ESSL 1.00 defines max/min only for float types; max(int, int) fails
        // Mali compile ("No matching overload") and blacks the VF, which renders
        // through the ESSL 1.00 program on every tier. The active-array clamp
        // must stay in float. (The ESSL 3.00 Bayer program may use int max.)
        val cpu = VfGpuImport.cpuFragmentShader()
        assertFalse("int max() breaks ESSL 1.00 compile", cpu.contains("max(u_lensActive"))
        assertTrue(cpu.contains("max(float(u_lensActive"))
    }

    @Test fun `lens content key is stable and size-sensitive`() {
        val gains = FloatArray(17 * 17 * 4) { 1f + (it % 7) * 0.1f }
        val base = VfGpuImport.lensContentKey(17, 17, gains)
        assertEquals(base, VfGpuImport.lensContentKey(17, 17, gains.copyOf()))
        assertFalse(base == VfGpuImport.lensContentKey(16, 17, gains))
        assertFalse(base == VfGpuImport.lensContentKey(17, 16, gains))
        val drifted = gains.copyOf().also { it[500] += 0.5f }
        assertFalse(base == VfGpuImport.lensContentKey(17, 17, drifted))
    }

    @Test fun `Vulkan recovery backoff doubles then caps`() {
        assertEquals(5000L, VfGpuImport.VULKAN_RECOVER_INITIAL_DELAY_MS)
        assertEquals(30000L, VfGpuImport.VULKAN_RECOVER_MAX_DELAY_MS)
        // 5s -> 10s -> 20s -> capped at 30s; a dead GPU is re-probed, never spun on.
        assertEquals(10000L, VfGpuImport.nextVulkanRecoverDelayMs(5000L))
        assertEquals(20000L, VfGpuImport.nextVulkanRecoverDelayMs(10000L))
        assertEquals(30000L, VfGpuImport.nextVulkanRecoverDelayMs(20000L))
        assertEquals(30000L, VfGpuImport.nextVulkanRecoverDelayMs(30000L))
    }

    @Test fun `Vulkan recovery backoff rejects non-positive delays`() {
        assertThrows(IllegalArgumentException::class.java) {
            VfGpuImport.nextVulkanRecoverDelayMs(0L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            VfGpuImport.nextVulkanRecoverDelayMs(-1000L)
        }
    }

    @Test fun `both shaders share the calibrated JPEG color path`() {
        val cpu = VfGpuImport.cpuFragmentShader()
        val gpu = VfGpuImport.gpuFragmentShader()
        for (marker in listOf(
            "u_camToAces",
            "u_cameraWhite",
            "smoothstep(vec3(0.70), vec3(0.99)"
        )) {
            assertTrue("CPU missing $marker", cpu.contains(marker))
            assertTrue("GPU missing $marker", gpu.contains(marker))
        }
    }

    @Test fun `VF JPEG tail dithers the LUT output`() {
        val tail = VfGpuImport.cpuFragmentShader()
        assertTrue("tail must dither 8-bit output", tail.contains("gl_FragCoord"))
        assertTrue("tail must quantize with one-LSB dither", tail.contains("/ 255.0"))
        assertTrue("LUT output is clamped after filtering", tail.contains("clamp(mix(c0, c1, fi), 0.0, 1.0)"))
    }

    @Test fun `both shaders select lens green parity from the CFA pattern`() {
        // Canonical Gr sits on the quad's even row only for RGGB/GRBG; GBRG/BGGR
        // carry it on the odd row, so the G-even/G-odd swap must account for the
        // pattern instead of assuming quad-relative row 0 (else greens get the
        // wrong vignette gain and color flings toward the corners).
        val cpu = VfGpuImport.cpuFragmentShader()
        val gpu = VfGpuImport.gpuFragmentShader()
        assertTrue("CPU missing u_lensGreenRow", cpu.contains("u_lensGreenRow"))
        assertTrue("GPU missing u_lensGreenRow", gpu.contains("u_lensGreenRow"))
        assertTrue(
            "CPU must offset the green swap by the Gr row",
            cpu.contains("mod(greenRow + float(u_lensGreenRow), 2.0)")
        )
        assertTrue(
            "GPU must offset the green swap by the Gr row",
            gpu.contains("(q.y + u_lensGreenRow) & 1")
        )
    }

    @Test fun `lens geometry preserves odd sensor rows beyond fp16 exact integers`() {
        // Reproduce the old conversion at 2049; its mod 2 selects the wrong gain.
        val roundedRow = VfGpuImport.halfBitsToFloat(VfGpuImport.floatToHalfBits(2049f))
        assertEquals(0f, roundedRow % 2f, 0f)
        assertEquals(1f, 2049f % 2f, 0f)
        for (shader in listOf(VfGpuImport.cpuFragmentShader(), VfGpuImport.gpuFragmentShader())) {
            assertTrue(shader.contains("vfLensGain(VFHP vec2 t)"))
            assertTrue(shader.contains("VFHP ivec2 ij"))
            assertTrue(shader.contains("VFHP ivec2 q"))
            assertTrue(shader.contains("VFHP vec2 uv"))
        }
        assertTrue(VfGpuImport.cpuFragmentShader().contains("VFHP float greenRow = float(q.y)"))
    }

    @Test fun `lens green row matches the Gr site for every CFA pattern`() {
        // Pinned: RGGB/GRBG carry Gr on the quad's even row, GBRG/BGGR on odd.
        val expected = intArrayOf(0, 0, 1, 1)
        for (cfa in 0..3) {
            val channels = RawPreviewGeometry.channels(cfa)
            assertEquals("CFA $cfa", expected[cfa], VfGpuImport.lensGreenRow(channels))
            // The single uniform relies on Gb taking the complementary row.
            assertEquals("CFA $cfa Gb row", 1 - expected[cfa], channels[2] / 2)
            // Mirror of the shader swap rule: Gr/Gb must land on G-even exactly
            // on even absolute rows, like LensShadingModel.gainAt (save path).
            for (quadRow in 0..1) {
                val swap = (quadRow + expected[cfa]) % 2 == 1
                val grRow = quadRow + expected[cfa]
                val gbRow = quadRow + (1 - expected[cfa])
                assertEquals("CFA $cfa Gr parity", grRow % 2 == 0, !swap)
                assertEquals("CFA $cfa Gb parity", gbRow % 2 == 0, swap)
            }
        }
    }

    @Test fun `lens green row rejects non-quad channel maps`() {
        assertThrows(IllegalArgumentException::class.java) {
            VfGpuImport.lensGreenRow(intArrayOf(0, 1, 2))
        }
    }

    @Test fun `lens recheck always runs without cache or across lenses`() {
        // No snapshot yet: every frame checks, so a late-appearing HAL map is
        // picked up immediately, never after a throttle delay.
        assertTrue(VfGpuImport.shouldRecheckLensMap(1000L, 999L, true, false))
        // Lens switch (new characteristics): recheck even inside the window.
        assertTrue(VfGpuImport.shouldRecheckLensMap(1000L, 999L, false, true))
    }

    @Test fun `lens recheck throttles to 1Hz once cached`() {
        assertEquals(1000L, VfGpuImport.LENS_RECHECK_MS)
        // 500 ms after verify: serve the cache, skip the gain-copy + hash.
        assertFalse(VfGpuImport.shouldRecheckLensMap(1500L, 1000L, true, true))
        // Window elapsed: re-verify the static map as a backstop.
        assertTrue(VfGpuImport.shouldRecheckLensMap(2000L, 1000L, true, true))
    }

    @Test fun `smooth approach converges monotonically without overshoot`() {
        var value = 0f
        var previous = value
        repeat(60) {
            value = VfGpuImport.smoothToward(value, 1.5f, 33L)
            assertTrue("monotonic up", value >= previous)
            assertTrue("no overshoot", value <= 1.5f)
            previous = value
        }
        assertEquals(1.5f, value, 1e-3f)
        repeat(60) {
            value = VfGpuImport.smoothToward(value, -1f, 33L)
            assertTrue("monotonic down", value <= previous)
            assertTrue("no undershoot", value >= -1f)
            previous = value
        }
        assertEquals(-1f, value, 1e-3f)
    }

    @Test fun `smooth approach holds on zero time and snaps on huge gaps`() {
        assertEquals(0.25f, VfGpuImport.smoothToward(0.25f, 1.5f, 0L), 0f)
        assertEquals(0.25f, VfGpuImport.smoothToward(0.25f, 1.5f, -10L), 0f)
        assertEquals(1.5f, VfGpuImport.smoothToward(0f, 1.5f, 2000L), 0f)
        assertEquals(1.5f, VfGpuImport.smoothToward(1.5f, 1.5f, 33L), 0f)
    }

    /** Local contrast binds its buffers between the RAW bind and the draw: a shared slot made the GPU read past their end. */
    @Test fun rawBufferSlotIsNotOneOfLocalContrasts() {
        val slots = Regex("layout\\(std430, binding = (\\d+)\\)")
        val ltm = slots.findAll(java.io.File("src/main/assets/shaders/ltm/ltm.glsl").readText()).map { it.groupValues[1].toInt() }.toSet()
        val raw = slots.findAll(VfGpuImport.gpuFragmentShader(fromBuffer = true)).map { it.groupValues[1].toInt() }.toList()
        assertEquals(setOf(0, 1, 2, 3, 4), ltm)
        assertEquals(listOf(VfEglImport.RAW_BINDING), raw)
        assertTrue(java.io.File("src/main/cpp/viewfinder/vf_egl_jni.cpp").readText().contains("RAW_BINDING = ${VfEglImport.RAW_BINDING};"))
        assertTrue(VfEglImport.RAW_BINDING !in ltm)
    }

    @org.junit.Test fun onePassStaysOffOnPowerVr() {
        org.junit.Assert.assertFalse(VfGpuImport.onePassSafe("PowerVR D-Series DXT-48-1536"))
        org.junit.Assert.assertFalse(VfGpuImport.onePassSafe(null))
        org.junit.Assert.assertTrue(VfGpuImport.onePassSafe("Mali-G615 MC2"))
        org.junit.Assert.assertTrue(VfGpuImport.onePassSafe("Adreno (TM) 750"))
        for (known in listOf("Mali-G615 MC2", "Mali-G715", "Adreno (TM) 750", "Adreno (TM) 830", "Adreno (TM) 840"))
            org.junit.Assert.assertTrue(known, VfGpuImport.onePassSafe(known, unproven = false))
        // ANGLE names the GPU below it and crashes all the same, also in test builds.
        for (angle in listOf("ANGLE (Samsung Xclipse 940) on Vulkan 1.3.279", "ANGLE (Qualcomm, Vulkan 1.3 (Adreno (TM) 750))", "ANGLE (ARM, Vulkan 1.3 (Mali-G715))"))
            for (unproven in listOf(false, true)) org.junit.Assert.assertFalse(angle, VfGpuImport.onePassSafe(angle, unproven))
        // The last resort after Vulkan stays for GPUs that are merely unknown.
        org.junit.Assert.assertTrue(VfGpuImport.rawTextureSafe("Adreno (TM) 619"))
        org.junit.Assert.assertFalse(VfGpuImport.rawTextureSafe("ANGLE (Imagination Technologies, Vulkan 1.4.317 (PowerVR C-Series))"))
        for (unknown in listOf("Adreno (TM) 619", "Adreno (TM) 730", "Mali-G78", "Mali-G68", "Samsung Xclipse 940", "PowerVR D-Series DXT-48-1536"))
            org.junit.Assert.assertFalse(unknown, VfGpuImport.onePassSafe(unknown, unproven = false))
    }

    @Test
    fun `highlight preview is switchable and leaves the old fade in place`() {
        for (shader in listOf(VfGpuImport.cpuFragmentShader(es3 = false), VfGpuImport.cpuFragmentShader(es3 = true))) {
            assertTrue(shader.contains("uniform float u_hl;"))
            assertEquals(1, Regex.fromLiteral("vec3 vfHl(vec3 r, vec3 code)").findAll(shader).count())
            // One call for the photo look, one for the plain RAW look; video keeps matching its recording.
            assertEquals(2, Regex.fromLiteral("= vfHl(").findAll(shader).count())
            assertTrue(shader.contains("else cam = mix(cam, u_cameraWhite, whiteBlend);"))
        }
    }
}
