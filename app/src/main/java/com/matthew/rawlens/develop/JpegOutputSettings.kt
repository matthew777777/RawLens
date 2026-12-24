// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.os.Build

/** Output contract captured with each shutter press; it never changes while that RAW is queued. */
data class JpegOutputSettings(
    val toneMapper: PhotoToneMapper = PhotoToneMapper.SIGMOID,
    val ultraHdr: Boolean = false,
    val activeDLighting: ActiveDLighting = ActiveDLighting.OFF,
    val displayP3: Boolean = false,
    val jpegQuality: Int = 100,
    val chromaSubsampling: JpegChromaSubsampling = JpegChromaSubsampling.YUV_422,
    /** darktable-style post-tone-map AgX primary outset multiplier: 0.0 = none, 1.0 = base, 2.0 = maximum. */
    val agxPurityBoost: Float = 1f,
    val agxLook: AgxLook = AgxLook.BASE,
    val agxContrast: Float = 1f,
    val agxSaturation: Float = 1f,
    val agxHuePreservation: Float = 0f,
    /** Stops below scene-linear middle gray covered by the log domain. Official AgX uses 10. */
    val agxShadowEv: Float = 10f,
    /** Stops above scene-linear middle gray covered by the log domain. Official AgX uses 6.5. */
    val agxHighlightEv: Float = 6.5f,
    val agxGamutCompression: Float = 0f,
    val adaptiveExposureAuto: Boolean = true,
    /**
     * Sky protection: a bias input of the learned scene meter
     * ([AdaptiveExposureTuning.skyProtection]) and the broad-highlight target
     * of local highlight compression. Range 0.6..1.0; lower holds skies and
     * windows further below white. Default 0.85.
     */
    val highlightSoftHeadroom: Float = 0.85f,
    /**
     * Learned scene meter ([SceneExposureModel]). Off = its built-in baseline
     * only: plain average metering (frame geometric mean to middle grey) plus
     * the night look below.
     */
    val sceneMeterNetwork: Boolean = true,
    /**
     * How dark night scenes stay: 0 = no night darkening, 1 = trained default
     * (-0.75 EV at full night, EV100 <= -2), 2 = -1.5 EV.
     */
    val sceneMeterNightLook: Float = 1f,
    /** Night look in NIGHT mode only (same scale); 0 = Night Sight brightness (normal AE). */
    val nightModeNightLook: Float = 1f,
    /** Settings: Night Sight tone mapping in NIGHT mode ([NightSightToneMap]); off by default. */
    val nightModeToneMapping: Boolean = false,
    /** Runtime, set per NIGHT capture: apply [NightSightToneMap] at [nightToneMapLux] scene lux. */
    val nightToneMapping: Boolean = false,
    val nightToneMapLux: Float = Float.NaN,
    /**
     * Merged HDR JPEGs (LK-R HDR bracket / highlight reconstruction): locally compress small, very
     * bright areas (lamps, sun) that the global curve would blow out ([LocalHighlightCompression]).
     * Off by default. Skipped with Ultra HDR, whose gain map needs the uncompressed highlights.
     */
    val localHighlightCompression: Boolean = false,
    /**
     * Clipping protection for every RAW-developed JPEG (single frames, imported DNGs, all merges):
     * runs [LocalHighlightCompression] on the final scene-linear frame, so only highlights that
     * would blow out are darkened. Off by default: the default JPEG and the DNG are unchanged.
     * Skipped with Ultra HDR.
     */
    val clippingProtection: Boolean = false,
    /**
     * Shared local tone mapping ([Ltm], [GlesLtm]) before the display mapper, on every photo and
     * the RAW viewfinder: holds bright skies and lamps under the mapper's white and lifts deep
     * shadows as far as their measured noise allows. Replaces [clippingProtection] while on.
     * Auto strength per mapper ([Ltm.autoStrength]). On by default.
     */
    val localToneMapping: Boolean = true,
    /** Runtime, set per capture: 0 day .. 1 full night for LTM ([Ltm.night]); no shadow lift at night. */
    val ltmNight: Float = 0f,
    /**
     * Highlight shoulder strength: 0..1. AgX: bypass to full strength.
     * AgX uses a per-channel exponential shoulder (knee 0.9, scale 0.8).
     * Basic Neutral varies the compression knee from 0.76 to 0.6 with a smooth
     * path to white; compression stays enabled at zero. Default 1.
     */
    val highlightShoulder: Float = 1f,
    /** Camera shadow lift, with near-black protection; zero bypasses it. */
    val shadowLift: Float = CameraToneBalance.DEFAULT_SHADOW_LIFT,
    /** Capped one-stop highlight pull before the selected display mapper. */
    val highlightRecovery: Float = 0f,
    /**
     * Fixed-center subject weight for the develop meter's brightness
     * placement (log-average only; highlight guards stay global). 0 =
     * uniform whole-frame metering. Range 0..3; default 0 (off).
     */
    val centerWeight: Float = 0f,
    /** Still-JPEG demosaic backend (HGF = own network, default; AMaZE; RCD via the Vulkan bridge). */
    val demosaic: JpegDemosaic = JpegDemosaic.HGF,
    /** Single Quad / 4x4 photos: HGF-U straight to RGB instead of remosaic + [demosaic]. DNGs and merges stay Bayer. */
    val quadDirect: Boolean = false,
    /** Post-demosaic false-color suppression + purple defringe (fused, no extra memory). */
    val chromaCleanup: ChromaCleanup = ChromaCleanup(),
    // RAWR-parity Full Ultra HDR encode parameters. The gain map is the
    // scene-linear HDR to SDR-base ratio (log2, normalized by
    // gainMapMin/MaxLog2), dual-encoded with the SDR base and assembled by
    // the native UltrahdrMux (MPF + GContainer XMP + hdrgm + ISO 21496-1).
    val gainmapQuality: Int = 92,
    /** Linear gain matching the SDR base's exposure domain. 1 = scene tap already exposed. */
    val hdrExposure: Float = 1f,
    /** Identity floor (1x): the file must never darken the base rendition. */
    val gainMapMinLog2: Float = 0f,
    val gainMapMaxLog2: Float = 4.7090998f,
    val gainmapGamma: Float = 1f,
    val gainmapOffsetSdr: Float = 0.015625f,
    val gainmapOffsetHdr: Float = 0.015625f,
    /** Chroma protection for saturated brights. 0 = off. */
    val satProtect: Float = 0.6f,
    /** Per-channel RGB map (hue survives a white SDR base). */
    val multiChannelMap: Boolean = true,
    /** Adaptive ceiling: p99.9 + margin, stepped, clamped to [fitFloor, displayCap]. */
    val gainMapFitMargin: Float = 0.25f,
    val gainMapFitStep: Float = 0.25f,
    val gainMapFitFloor: Float = 1f,
    val gainMapDisplayCap: Float = 2f,
    val shoulderWidth: Float = 0.5f,
    val shoulderKneeBelowMax: Float = 0.5f,
    /** Luma baseline floor share (0 disables). */
    val baseShare: Float = 0f,
    val baseExponent: Float = 0.4f,
    /** Soft-knee chroma compression around the per-pixel channel mean. */
    val chromaKnee: Float = 0.05f,
    /**
     * darktable inpaint opposed on normalized Bayer data before demosaic.
     * Repairs clipped photosites; disable to compare with the measured CFA.
     */
    val hlReconstruction: Boolean = true,
    /** B&W photosite mode (after rwmono); OFF keeps the colour develop. */
    val mono: MonoSettings = MonoSettings(),
    /** Sigmoid / ACES 2.0 / Basic look controls (neutral defaults). */
    val toneLook: ToneLookSettings = ToneLookSettings(),
    val photoLut: PhotoLutLook? = null
) {
    /**
     * Expand the existing AgX shadow range to restore middle grey after protection.
     * Solve the normalized AgX grey anchor after the shared camera shadow lift.
     * This also lifts shadows more than highlights; no extra shader/pass or LUT.
     * Kept separate from the stored knob so repeated resolution is idempotent.
     */
    val effectiveAgxShadowEv: Float get() {
        if (activeDLighting == ActiveDLighting.OFF) return agxShadowEv
        // Solve the original grey restoration after the camera toe. Its nonlinear
        // lift already compensates part of capture protection; do not add it twice.
        val grey = .18f * CameraToneBalance.gain(.18f, shadowLift, highlightRecovery)
        val protectedGrey = (.18 * kotlin.math.exp(-activeDLighting.protectionEv * kotlin.math.ln(2.0))).toFloat()
        val liftedProtected = protectedGrey * CameraToneBalance.gain(protectedGrey, shadowLift, highlightRecovery)
        val logGrey = kotlin.math.ln((grey / .18f).toDouble()) / kotlin.math.ln(2.0)
        val bias = kotlin.math.ln((grey / liftedProtected).toDouble()) / kotlin.math.ln(2.0)
        val h = agxHighlightEv.coerceAtLeast(3f)
        return (agxShadowEv + bias.toFloat() * (agxShadowEv + h) /
            (h - logGrey.toFloat()).coerceAtLeast(.1f)).coerceAtMost(18f)
    }

    /** Ultra HDR is an Android 14 (API 34) platform JPEG feature. */
    fun resolvedForPlatform(): JpegOutputSettings {
        fun bounded(value: Float, minimum: Float, maximum: Float, fallback: Float): Float =
            value.takeIf(Float::isFinite)?.coerceIn(minimum, maximum) ?: fallback
        // Bound the map floor before the ceiling so a wild floor can never
        // invert the coerceIn range below (which would throw). The floor
        // stops 0.25 EV under the 8 EV ceiling so the ceiling range stays valid.
        val boundedMinLog2 = bounded(gainMapMinLog2, -8f, 7.75f, 0f)
        val boundedFitFloor = bounded(gainMapFitFloor, 0f, 4f, 1f)
        return copy(
            ultraHdr = ultraHdr && Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE,
            jpegQuality = jpegQuality.coerceIn(1, 100),
            agxPurityBoost = bounded(agxPurityBoost, 0f, 2f, 1f),
            agxContrast = bounded(agxContrast, 0.5f, 1.5f, 1f),
            agxSaturation = bounded(agxSaturation, 0f, 2f, 1f),
            agxHuePreservation = bounded(agxHuePreservation, 0f, 1f, 0f),
            agxShadowEv = bounded(agxShadowEv, 4f, 14f, 10f),
            agxHighlightEv = bounded(agxHighlightEv, 3f, 10f, 6.5f),
            agxGamutCompression = bounded(agxGamutCompression, 0f, 1f, 0f),
            highlightSoftHeadroom = bounded(highlightSoftHeadroom, 0.6f, 1f, 0.85f),
            sceneMeterNightLook = bounded(sceneMeterNightLook, 0f, 2f, 1f),
            nightModeNightLook = bounded(nightModeNightLook, 0f, 2f, 1f),
            highlightShoulder = bounded(highlightShoulder, 0f, 1f, 1f),
            shadowLift = bounded(shadowLift, 0f, 1f, CameraToneBalance.DEFAULT_SHADOW_LIFT),
            highlightRecovery = bounded(highlightRecovery, 0f, 1f, 0f),
            toneLook = toneLook.bounded(),
            centerWeight = bounded(centerWeight, 0f, 3f, 0f),
            gainmapQuality = gainmapQuality.coerceIn(1, 100),
            hdrExposure = bounded(hdrExposure, 1e-6f, 1024f, 1f),
            gainMapMinLog2 = boundedMinLog2,
            gainMapMaxLog2 = bounded(gainMapMaxLog2, boundedMinLog2 + 0.25f, 8f, 4.7090998f),
            gainmapGamma = bounded(gainmapGamma, 0.1f, 4f, 1f),
            gainmapOffsetSdr = bounded(gainmapOffsetSdr, 0f, 1f, 0.015625f),
            gainmapOffsetHdr = bounded(gainmapOffsetHdr, 0f, 1f, 0.015625f),
            satProtect = bounded(satProtect, 0f, 1f, 0.6f),
            gainMapFitMargin = bounded(gainMapFitMargin, 0f, 2f, 0.25f),
            gainMapFitStep = bounded(gainMapFitStep, 0.05f, 2f, 0.25f),
            gainMapFitFloor = boundedFitFloor,
            gainMapDisplayCap = bounded(gainMapDisplayCap, boundedFitFloor, 8f, 2f),
            shoulderWidth = bounded(shoulderWidth, 0f, 4f, 0.5f),
            shoulderKneeBelowMax = bounded(shoulderKneeBelowMax, 0f, 4f, 0.5f),
            baseShare = bounded(baseShare, 0f, 2f, 0f),
            baseExponent = bounded(baseExponent, 0.05f, 4f, 0.4f),
            chromaKnee = bounded(chromaKnee, 0.001f, 1f, 0.05f)
        )
    }
}
