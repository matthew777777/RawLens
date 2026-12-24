// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.SharedPreferences

/**
 * Merges-screen settings builders. Mirrors MainActivity's private
 * [jpegOutputSettings][jxlOutputSettings][denoiseSettings] builders
 * key-for-key so offline merges develop with the same JPEG/JXL and denoise
 * tuning as immediate merges; if those builders gain a knob, mirror it here.
 */
internal object MergeScreenSettings {
    /** New offline jobs produce a developed photo; explicit RAW choices stay persisted. */
    fun outputFormat(value: String?): CaptureFormat =
        CaptureFormat.entries.firstOrNull { it.name == value } ?: CaptureFormat.JPEG

    fun jpeg(prefs: SharedPreferences, photoLut: PhotoLutLook? = null): JpegOutputSettings = JpegOutputSettings(
        photoLut = photoLut,
        activeDLighting = ActiveDLighting.fromName(prefs.getString(ActiveDLighting.PREFERENCE_KEY, null)),
        ultraHdr = prefs.getBoolean(MainActivity.KEY_JPEG_ULTRA_HDR, false),
        displayP3 = prefs.getBoolean(MainActivity.KEY_JPEG_DISPLAY_P3, false),
        localHighlightCompression = prefs.getBoolean(MainActivity.KEY_JPEG_LOCAL_HIGHLIGHTS, false),
        clippingProtection = prefs.getBoolean(MainActivity.KEY_JPEG_CLIPPING_PROTECTION, false),
        localToneMapping = prefs.getBoolean(MainActivity.KEY_JPEG_LOCAL_TONE_MAPPING, true),
        jpegQuality = prefs.getInt(MainActivity.KEY_JPEG_QUALITY, 100),
        chromaSubsampling = JpegChromaSubsampling.fromPreference(
            prefs.getString(MainActivity.KEY_JPEG_CHROMA_SUBSAMPLING, null)
        ),
        demosaic = JpegDemosaic.load(prefs),
        quadDirect = prefs.getBoolean(MainActivity.KEY_JPEG_QUAD_DIRECT, false),
        chromaCleanup = ChromaCleanup.read(prefs),
        toneMapper = PhotoToneMapper.fromPreference(prefs.getString(PhotoToneMapper.PREFERENCE_KEY, null)),
        agxPurityBoost = prefs.getFloat(MainActivity.KEY_JPEG_AGX_PURITY, 1f),
        agxLook = AgxLook.fromPreference(prefs.getString(AgxLook.PREFERENCE_KEY, null)),
        agxContrast = prefs.getFloat(MainActivity.KEY_JPEG_AGX_CONTRAST, 1f),
        agxSaturation = prefs.getFloat(MainActivity.KEY_JPEG_AGX_SATURATION, 1f),
        agxHuePreservation = prefs.getFloat(MainActivity.KEY_JPEG_AGX_HUE, 0f),
        agxShadowEv = prefs.getFloat(MainActivity.KEY_JPEG_AGX_SHADOW_EV, 10f),
        agxHighlightEv = prefs.getFloat(MainActivity.KEY_JPEG_AGX_HIGHLIGHT_EV, 6.5f),
        agxGamutCompression = prefs.getFloat(MainActivity.KEY_JPEG_AGX_GAMUT, 0f),
        adaptiveExposureAuto = prefs.getBoolean(MainActivity.KEY_JPEG_ADAPTIVE_EXPOSURE, true),
        highlightSoftHeadroom = prefs.getFloat(MainActivity.KEY_JPEG_SKY_PROTECTION, 0.85f),
        sceneMeterNetwork = prefs.getBoolean(MainActivity.KEY_SCENE_METER_NETWORK, true),
        sceneMeterNightLook = prefs.getFloat(MainActivity.KEY_SCENE_METER_NIGHT_LOOK, 1f),
        nightModeNightLook = prefs.getFloat(MainActivity.KEY_NIGHT_MODE_NIGHT_LOOK, 1f),
        nightModeToneMapping = prefs.getBoolean(MainActivity.KEY_NIGHT_MODE_TONE_MAPPING, false),
        shadowLift = prefs.getFloat(CameraToneBalance.KEY_SHADOW_LIFT, CameraToneBalance.DEFAULT_SHADOW_LIFT),
        highlightRecovery = prefs.getFloat(CameraToneBalance.KEY_HIGHLIGHT_RECOVERY, 0f),
        highlightShoulder = prefs.getFloat(MainActivity.KEY_JPEG_HIGHLIGHT_SHOULDER, 1f),
        hlReconstruction = prefs.getBoolean(MainActivity.KEY_JPEG_HL_RECONSTRUCTION, true),
        toneLook = ToneLookSettings.load(prefs)
    ).resolvedForPlatform()

    /** JPEG XL container options (darktable parity); same defaults as MainActivity. */
    fun jxl(prefs: SharedPreferences): JxlOutputSettings = JxlOutputSettings.fromPreferences(
        bitDepthName = prefs.getString(MainActivity.KEY_JXL_BIT_DEPTH, null),
        pixelTypeName = prefs.getString(MainActivity.KEY_JXL_PIXEL_TYPE, null),
        quality = prefs.getInt(MainActivity.KEY_JXL_QUALITY, 100),
        effort = prefs.getInt(MainActivity.KEY_JXL_EFFORT, 7),
        decodingSpeed = prefs.getInt(MainActivity.KEY_JXL_DECODING_SPEED, 0),
        displayP3 = prefs.getBoolean(MainActivity.KEY_JXL_DISPLAY_P3, false),
        hdrTransferName = prefs.getString(MainActivity.KEY_JXL_HDR_TRANSFER, null)
    )

    fun saveJxl(prefs: SharedPreferences, settings: JxlOutputSettings) {
        prefs.edit()
            .putString(MainActivity.KEY_JXL_BIT_DEPTH, settings.bitDepth.name)
            .putString(MainActivity.KEY_JXL_PIXEL_TYPE, settings.pixelType.name)
            .putInt(MainActivity.KEY_JXL_QUALITY, settings.quality)
            .putInt(MainActivity.KEY_JXL_EFFORT, settings.effort)
            .putInt(MainActivity.KEY_JXL_DECODING_SPEED, settings.decodingSpeed)
            .putBoolean(MainActivity.KEY_JXL_DISPLAY_P3, settings.displayP3)
            .putString(MainActivity.KEY_JXL_HDR_TRANSFER, settings.hdrTransfer.name)
            .apply()
    }

    /** Developed-still container shared with shutter captures. */
    fun developedFormat(prefs: SharedPreferences): DevelopedFormat =
        DevelopedFormat.fromPreference(prefs.getString(MainActivity.KEY_DEVELOPED_FORMAT, null))

    fun denoise(prefs: SharedPreferences): DenoiseSettings = DenoiseSettings.read(prefs)
}
