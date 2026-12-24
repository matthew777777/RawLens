// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.Build

/**
 * Built-in lens setups for known phones, ported from rawr's device profiles
 * (github.com/adityawarmanfw/rawr, GPL-3.0, app/src/main/cpp/camera/profiles,
 * revision b6c05a0). Only lenses RawLens can run today are included: plain
 * routes and session sensor-mode keys with fixed levels. vivo's
 * full-size H/F lenses are from revision e01fb01; OPPO X9U's H lenses from 77ad87e. Galaxy S26 Ultra
 * is from the rawr fork patch "s26-ultra-on-debug" (base 88d77f5b, profile version 14); the other Galaxy
 * profiles from the rawr Galaxy fork build v7.1 (fe181c8e). The POCO F7
 * entry is dump-based (f7 cam0 characteristics) on the Xiaomi 17 Ultra recipe (PhotonCamera/rawr:
 * current_mode row 0 + remosaic on the still, photo use-case 0x80103, operating mode 0).
 *
 * Applying a profile writes the same per-lens stores the Lenses page edits;
 * a second lens on one camera ID becomes a virtual lens on that route.
 */
internal object DeviceLensProfiles {

    data class Lens(
        /** Switcher name, rawr's lens id ("UW", "D14"). */
        val name: String,
        val cameraId: String,
        /** "RAW10"; null = RAW_SENSOR (rawr's RAW16). */
        val rawFormat: String? = null,
        val rawSize: String? = null,
        /** Session-scope Int32 vendor keys. */
        val sessionKeys: List<Pair<String, Int>> = emptyList(),
        /** Fixed RGGB black and white level; null = the camera's dynamic levels. */
        val black: Double? = null,
        val white: Double? = null,
        val photo: Photo? = null,
        /** Request-scope Int32 vendor keys (OPPO agingtest sensor modes). */
        val requestKeys: List<Pair<String, Int>> = emptyList(),
        /** Every frame is a 2x2 Quad mosaic (in-sensor crop): [QuadCrop] remosaics it. */
        val quad: Boolean = false,
        /** Not known whether this crop mode delivers Quad pixels: decided from the live frames ([QuadCrop.Check]). */
        val quadCheck: Boolean = false,
        /** Drained stream beside the RAW-only viewfinder (S26 Ultra ultra-wide, routed through camera 20). */
        val companion: PrivateStream? = null,
        /** Fixed RAW preview FPS for this lens (0 = the camera's default policy). */
        val rawPreviewFps: Int = 0,
        /** Vendor session operating mode of this lens's session (0 = default). */
        val operatingMode: Int = 0,
        /** Typed vendor keys of any type and scope (rawr Xiaomi float zoom code, byte arrays). */
        val entries: List<VendorKeyEntry> = emptyList(),
        /** Lens calibration when the camera reports none (rawr image.distortion): VF, JPEG and DNG. */
        val distortion: ProfileLensDistortion.Rational? = null,
        /**
         * Same lens on a phone that hides [cameraId] from this app (Galaxy S26 Ultra log 2026-12-21: 20, 52, 54
         * and 58 absent, 0/2, 0/6 and 0/7 present). See [resolve].
         */
        val fallbackId: String? = null,
        /** Never the route's own settings: someone may use [cameraId] as a plain lens without this profile. */
        val ownKey: Boolean = false,
        /** PROGRAM AE start values, written only while the lens still has the defaults ([seedsProgram]). */
        val program: ProgramAeProfile? = null,
    )

    /** Own file: a lens profile ZIP carries them too ([LensRecipe]). */
    typealias PrivateStream = LensStream
    typealias Photo = LensPhoto

    private fun x300Photo(width: Int, height: Int) = Photo(width, height, separateSession = false,
        keys = listOf(
            (if (width > 10000) "vivo.control.ultra_highresolution" else "vivo.control.ai_highresolution") to 1,
            "vivo.control.is_ProRaw_on" to 2,
            "vivo.control.is_pro_mode" to 1,
            "vivo.control.scenery.subfunction" to 5),
        stillKeys = listOf("com.vivo.current_ui_module" to 74),
        buffers = if (width > 10000) 2 else 4)

    private fun x200Photo(width: Int, height: Int, mode: Int, block: Int = 1, order: Int? = null) =
        Photo(width, height, separateSession = true, stillKeys = listOf(FORCE_MODE to mode),
            buffers = if (width > 10000) 2 else 4, block = block, colourOrder = order,
            // 200 MP beside a preview stream is not proven anywhere: it keeps rawr's route.
            live = width <= 10000)

    /**
     * rawr oppo_x9u_50mp_native_raw (77ad87e): 50 MP native Quad RAW10 still in the viewfinder
     * session, no preview/companion, engineer-camera mode on the still, remosaiced by us.
     */
    private fun oppoPhoto(
        width: Int, height: Int, mode: Int?, block: Int = 2,
        format: Int = android.graphics.ImageFormat.RAW10,
    ) = Photo(width, height, separateSession = false,
        stillKeys = listOfNotNull(mode?.let { OPPO_MODE to it }), buffers = 2, block = block,
        format = format, vivoStill = false,
        sessionEntries = listOf(
            VendorKeyEntry("com.oplus.is.sdk.camera.package", VendorKeyType.BYTE, VendorKeyScope.SESSION, "1"),
            VendorKeyEntry("com.oplus.is.from.extension", VendorKeyType.INT, VendorKeyScope.SESSION, "1"),
        ))

    /**
     * POCO F7 (onyx) full-size still on the recipe PhotonCamera (bjzhou, Xiaomi 17 Ultra
     * Ultra-HD) and rawr (xiaomi_17_ultra / xiaomi_15_ultra profiles) both use: operating mode 0,
     * the photo stream tagged with the full-resolution RAW use case (0x80103), a small drained
     * companion stream in the still session, and on the still itself the sensor-mode row
     * ([VendorSensorModePolicy.CURRENT_MODE] = [0], the dump's first 8192x6144@15 row) plus
     * remosaic so the HAL returns an ordinary Bayer frame. Mode 0 without the row key configured
     * the stream but left the sensor binned (2026-12-13). The still runs in a session of its own
     * (PhotonCamera's shape): in the mixed session the sensor latched into row 0 after the still
     * and starved the binned RAW preview until the HAL errored (logcat 2026-12-13). A HAL that
     * still stays binned is caught by [binnedGuard].
     */
    private fun pocoPhoto() = Photo(8192, 6144, separateSession = true,
        buffers = 2, block = 1, vivoStill = false, binnedGuard = true,
        useCase = XIAOMI_FULL_RES_RAW_USE_CASE,
        // YUV companion (PhotonCamera's shape): AF converges in the photo session itself —
        // a PRIVATE dummy stream never produced a converged state on MiCam (2026-12-13 log).
        // Settle is a max wait; the still fires early once AF converges (1500 ms cap).
        preview = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888), settleMs = 1500L,
        stillEntries = listOf(
            VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY,
                VendorKeyScope.REQUEST, "0"),
            VendorKeyEntry("xiaomi.remosaic.enabled", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"),
        ))

    /**
     * OPPO Find X7 / X8 Ultra full-size still: a photo session of its own in the vendor operating mode
     * [OPPO_FULL_SIZE_SESSION], the engineer-camera sensor mode (a byte) on the session and on the still,
     * PREVIEW template and intent, CPU-readable reader. [block] 2 = the sensor's own Quad mosaic in
     * [order] (Camera2 CFA code), remosaiced by RawLens; 1 = Bayer from the HAL.
     */
    private fun oppoEngineerPhoto(
        mode: Int, block: Int, order: Int?, format: Int = android.graphics.ImageFormat.RAW_SENSOR,
        minFrameNs: Long = 0L,
    ) = Photo(8192, 6144, separateSession = true, buffers = 2, block = block, colourOrder = order,
        format = format, vivoStill = false, sessionMode = OPPO_FULL_SIZE_SESSION, previewRequests = true,
        minFrameNs = minFrameNs, cpuUsage = true,
        stillEntries = listOf(
            VendorKeyEntry(OPPO_MODE, VendorKeyType.BYTE, VendorKeyScope.SESSION, "$mode"),
            VendorKeyEntry(OPPO_MODE, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "$mode"),
        ))

    /** OPPO vendor session mode of the X7 / X8 Ultra full-size sensor modes (0x9002). */
    private const val OPPO_FULL_SIZE_SESSION = 0x9002

    /** OPPO vendor session mode of the X9 Ultra binned-viewfinder + full-size photo session (0x8009). */
    private const val OPPO_X9U_PHOTO_SESSION = 0x8009

    /**
     * rawr Xiaomi photo lens (xiaomi_15 / 15_ultra / 17_ultra profiles, utalpt fork 13f4868): the full-size
     * output sits in the viewfinder session with the full-res use case, and the still alone carries the
     * sensor-mode row ([mode]) and, when [remosaic], xiaomi.remosaic.enabled = 1.
     */
    private fun xiaomiPhoto(
        width: Int, height: Int, mode: Int?, remosaic: Boolean, block: Int = 1,
        format: Int = android.graphics.ImageFormat.RAW_SENSOR, useCase: Boolean = true,
        remosaicOffLive: Boolean = false,
    ) = Photo(width, height, separateSession = false, buffers = 2, block = block, format = format,
        vivoStill = false, binnedGuard = block == 1, useCase = if (useCase) XIAOMI_FULL_RES_RAW_USE_CASE else 0L,
        stillEntries = listOfNotNull(
            mode?.let { VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "$it") },
            VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1").takeIf { remosaic },
        ))

    /**
     * Xiaomi 14 Ultra 50 MP, the route RawLens Probe got through on all four rear lenses (2026-12-23): opened
     * directly, a session with the full-size RAW alone, single shots. A repeating full-size stream kills its HAL.
     */
    private fun auroraPhoto() = Photo(8192, 6144, separateSession = true, buffers = 2, vivoStill = false,
        binnedGuard = true, holdFocus = true, vendorUsage = true, leadFrame = true,
        stillEntries = listOf(VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"), XIAOMI_CLIENT))

    /**
     * The same lens as Xiaomi's own ManualSuperHD session, from the rawr X14U fork (apos-fandango/rawr-xiaomi14u and a
     * tester's 5x profile, 2026-12-15): there the full-size stream repeats. Not seen on a phone by us; compare with [auroraPhoto].
     */
    private fun auroraSuperHd() = Photo(8192, 6144, separateSession = true, buffers = 3, vivoStill = false,
        binnedGuard = true, holdFocus = true, vendorUsage = true, cpuUsage = true, leadFrames = 4,
        useCase = 65540L, sessionMode = 36871, minFrameNs = 66_666_667L, settleMs = 500L,
        idleStream = PrivateStream(1440, 1080, 0L, android.graphics.ImageFormat.YUV_420_888),
        stillEntries = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map {
            VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, it, "1") })

    /** The probe sent this with every 14 Ultra mode that worked. */
    private val XIAOMI_CLIENT = VendorKeyEntry("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING, VendorKeyScope.SESSION,
        "com.android.camera")
    private fun auroraMode(mode: Int) = VendorKeyScope.entries.map {
        VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, it, "$mode") } + XIAOMI_CLIENT

    /** Sent after the app's own OIS mode, so it wins on every request of the lens. */
    private val OIS_OFF = listOf(VendorKeyEntry("android.lens.opticalStabilizationMode",
        VendorKeyType.INT, VendorKeyScope.REQUEST, "0"))

    private const val XIAOMI_REMOSAIC = "xiaomi.remosaic.enabled"

    /** Request-scope sensor-mode row (rawr "request" current_mode: DCG, in-sensor zoom). */
    private fun xiaomiMode(mode: Int) =
        VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "$mode")

    /** 17 Ultra tele: rawr pins the HAL zoom code at 4.3 on every tele request. */
    private val XIAOMI_17U_TELE = listOf(
        VendorKeyEntry("xiaomi.zoomRatio.debug.zoomRatioDebugEnable", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
        VendorKeyEntry("xiaomi.zoomRatio.debug.setZoomRatioCode", VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "4.3"),
    )

    /** 17 Ultra 200 MP tele (rawr "200>50"): RAW10 4x4 photo, opMode 36868, private companion, remosaic still-only. */
    private val XIAOMI_17U_200_COMPANION = PrivateStream(1440, 1080, 0L)

    /** Xiaomi full-resolution RAW stream use case (PhotonCamera/rawr photo streams). */
    private const val XIAOMI_FULL_RES_RAW_USE_CASE = 0x80103L

    private const val SAMSUNG_RAW_USE_CASE = LensPhoto.SAMSUNG_RAW_USE_CASE
    private const val SAMSUNG_PREVIEW_USE_CASE = 65536L
    private val SAMSUNG_COMPANION = PrivateStream(1920, 1440, SAMSUNG_PREVIEW_USE_CASE)

    /** S26 Ultra 50 MP through a physical camera of logical 20: without the preview the buffer stays a quarter full. */
    private fun samsungPhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 2,
        stillKeys = listOf(
            "samsung.android.control.shootingMode" to 39,
            "samsung.android.control.adaptivePixelMode" to 0),
        useCase = SAMSUNG_RAW_USE_CASE, preview = SAMSUNG_COMPANION, settleMs = 1500L, holdFocus = true)

    /**
     * S26 Ultra main: rawr's live 50 MP session (full-size RAW beside a private preview, keys on session and
     * requests). Here the preview repeats and the RAW output fills on the still, so focus is settled and a burst
     * needs no session change per frame. A HAL that refuses it, or stays binned, gets the separate photo session.
     */
    private fun samsungMainPhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 2,
        stillKeys = listOf(
            "samsung.android.control.shootingMode" to 39,
            "samsung.android.lens.opticalStabilizationOperationMode" to 0),
        stillEntries = listOf(
            VendorKeyEntry("samsung.android.sensor.pixelMode", VendorKeyType.BYTE, VendorKeyScope.SESSION, "0"),
            VendorKeyEntry("samsung.android.sensor.pixelMode", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "0"),
            VendorKeyEntry("samsung.android.sensor.streamType", VendorKeyType.INT, VendorKeyScope.REQUEST, "0")),
        useCase = SAMSUNG_RAW_USE_CASE, preview = PrivateStream(1440, 1080, SAMSUNG_PREVIEW_USE_CASE), settleMs = 1500L,
        live = true, liveKeys = true, holdFocus = true)

    private const val SAMSUNG_SHOOTING_MODE = "samsung.android.control.shootingMode"
    private const val SAMSUNG_ADAPTIVE_PIXEL = "samsung.android.control.adaptivePixelMode"

    /** 50 MP output inside the 12 MP RAW viewfinder session (Galaxy S22+ to S25 Ultra and Z Fold: no blackout). */
    private fun samsungInSessionPhoto() = Photo(8160, 6120, separateSession = false, vivoStill = false, buffers = 2,
        keys = listOf(SAMSUNG_SHOOTING_MODE to 39, SAMSUNG_ADAPTIVE_PIXEL to 0),
        useCase = SAMSUNG_RAW_USE_CASE, binnedGuard = true)

    /** S24 Ultra "1x 50MP Live": continuous full-size session on the main sensor of logical 0. */
    private fun samsungLivePhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 2,
        stillKeys = listOf(SAMSUNG_SHOOTING_MODE to 39, SAMSUNG_ADAPTIVE_PIXEL to 0),
        useCase = SAMSUNG_RAW_USE_CASE, preview = SAMSUNG_COMPANION, settleMs = 1500L,
        live = true, liveKeys = true, holdFocus = true)

    /** Region variants of one Galaxy model: "S948" -> SM-S948B, U, U1, N, W, E and the Chinese SM-S9480. */
    private fun galaxy(vararg numbers: String): Set<String> =
        numbers.flatMap { n -> listOf("B", "U", "U1", "N", "W", "E", "0").map { "SM-$n$it" } }.toSet()

    /** Ultra-wide of the Ultra and newer Fold phones: physical 58 of the hidden logical 20, else 2 of logical 0. */
    private fun galaxyWide(size: String) =
        Lens("0.6x", "20/58", rawSize = size, companion = SAMSUNG_COMPANION, fallbackId = "0/2")
    private fun galaxyTele(name: String, id: String, fallback: String, size: String) =
        Lens(name, id, rawSize = size, fallbackId = fallback)
    private val GALAXY_MAIN = Lens("1x", "0", rawSize = "4080x3060")
    private val GALAXY_MAIN_50 = Lens("H1x", "0", rawSize = "4080x3060", photo = samsungInSessionPhoto())
    private val GALAXY_WIDE_50 =
        Lens("H0.6", "20/58", rawSize = "4080x3060", photo = samsungInSessionPhoto(), fallbackId = "0/2")
    private val GALAXY_5X_50 =
        Lens("H5x", "20/54", rawSize = "4080x3060", photo = samsungInSessionPhoto(), fallbackId = "0/7")

    /**
     * Find X9 Ultra PROGRAM AE from RawLUX R1.0 (github.com/koboltzz/RawLUX, GPL-3.0-or-later), matched by its
     * author on the phone so the four rear cameras come out equally bright. [slow] = its fixed 1/15 s
     * shutter limit, only on the lenses it was tried on; the others keep the automatic safe shutter.
     */
    private fun x9uProgram(evBias: Float, slow: Boolean = false) = ProgramAeProfile(
        balance = 0.5f, evBias = evBias, useAutoSafeShutter = !slow,
        shutterMaxNanos = if (slow) 66_666_666L else 0L)
    private const val X9U_EV_WIDE_10X = -0.20f
    private const val X9U_EV_MAIN_3X = -0.55f
    /**
     * RawLens 2.4.67 and RawLUX develop P and S at half the meter's correction; the EVs above were tuned with that.
     * At full strength the main camera came out too bright in the centre in P (tester, 2.4.69 and later).
     */
    private const val X9U_METER_STRENGTH = 0.5f

    /** Nobody has tuned this lens yet: no saved profile, or one that still equals the defaults. */
    internal fun seedsProgram(saved: ProgramAeProfile?): Boolean =
        saved == null || saved == ProgramAeProfile.NEW_LENS || saved == ProgramAeProfile()

    data class Profile(
        val id: String,
        val name: String,
        val description: String,
        val models: Set<String>,
        /** Build.DEVICE codenames the profile is made for (model strings vary by region). */
        val devices: Set<String> = emptySet(),
        /** Probe a no-remosaic twin of the first photo lens on load; add it only if it delivers Quad. */
        val probeNativeQuad: Boolean = false,
        val lenses: List<Lens>,
        /**
         * Live RAW requests say PREVIEW, not ZERO_SHUTTER_LAG (rawr "minimal" request defaults). OPPO's HAL holds
         * OIS more centred for capture intents; the X9U tele shook more than in rawr (tester 2026-12-09).
         */
        val previewIntent: Boolean = false,
        /** Lenses that do not advertise OIS keep the template's OIS value (PhotonVidCam): no key, no hidden-OIS trial. */
        val templateOis: Boolean = false,
        /**
         * Share of the scene meter's correction the develop applies in PROGRAM and shutter priority. Below 1 the
         * capture exposure keeps part of its say, and the profile's EV acts at capture only (see [programMeterStrength]).
         */
        val programMeterStrength: Float = 1f,
        /** "Open camera as" package set on load when it is off (hidden lenses listed to that caller only). */
        val callerPackage: String? = null,
    )

    /** Virtual lenses created by a profile carry this id prefix, so reloading replaces them. */
    const val VIRTUAL_PREFIX = "dp_"

    const val FORCE_MODE = "vivo.control.forceSensorMode"

    val all: List<Profile> = listOf(
        Profile(
            id = "vivo_x300_pro",
            name = "vivo X300 Pro",
            description = "Ultra-wide, main and 3.5× telephoto at full RAW16 size.",
            models = setOf("V2514", "V2502A", "V2502DA"),
            lenses = listOf(
                Lens("UW", "4", rawSize = "4080x3060"),
                Lens("1x", "2", rawSize = "4096x3072"),
                Lens("3.5x", "3", rawSize = "4080x3072"),
            ),
        ),
        Profile(
            id = "vivo_x300_ultra",
            name = "vivo X300 Ultra",
            description = "Sensor modes per lens: L = RAW10 live modes, D = 14-bit DCG RAW16, " +
                "Z = in-sensor zoom, H = 50 MP and F = 200 MP single photos.",
            models = setOf("V2562", "V2547A", "V2547DA"),
            lenses = listOf(
                Lens("L14", "4", "RAW10", "4096x3072", listOf(FORCE_MODE to 17)),
                Lens("D14", "4", null, "4096x3072", listOf(FORCE_MODE to 23), 1024.0, 8712.0),
                Lens("L35", "3", "RAW10", "4080x3064", listOf(FORCE_MODE to 31)),
                Lens("D35", "3", null, "4080x3064", listOf(FORCE_MODE to 17), 1024.0, 8712.0),
                Lens("L85", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 23)),
                Lens("D85", "5", null, "4080x3072", listOf(FORCE_MODE to 19), 1024.0, 16383.0),
                Lens("Z170", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 31), 64.0, 1023.0),
                Lens("Z340", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 6), 64.0, 1023.0),
                Lens("H14", "4", null, "4096x3072", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("H35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("H85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("F35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x300Photo(16320, 12256)),
                Lens("F85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0, x300Photo(16320, 12288)),
            ),
        ),
        Profile(
            id = "vivo_x200_ultra",
            name = "vivo X200 Ultra",
            description = "Standard lenses, H = 50 MP and F = 200 MP sensor mode saved at 50 MP, single photos.",
            models = setOf("V2454A", "V2454", "V2454DA"),
            lenses = listOf(
                Lens("14", "4", null, null, emptyList(), 64.0, 1023.0, distortion = ProfileLensDistortion.VIVO_X200U_UW),
                Lens("35", "3", null, "4096x3072", emptyList(), 64.0, 1023.0),
                Lens("85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0),
                Lens("H14", "4", null, null, emptyList(), 64.0, 1023.0, x200Photo(8192, 6144, 0),
                    distortion = ProfileLensDistortion.VIVO_X200U_UW),
                Lens("H35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x200Photo(8192, 6144, 13)),
                Lens("Q35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x200Photo(8192, 6144, 4, block = 2, order = 3)),
                Lens("H85", "5", null, "4080x3072", photo = x200Photo(8160, 6144, 1, block = 2, order = 3)),
                Lens("F85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0,
                    x200Photo(16320, 12288, 0, block = 4, order = 3)),
                Lens("SELF", "1"),
            ),
            previewIntent = true,
            templateOis = true,
        ),
        Profile(
            id = "oppo_x9u_standard",
            name = "OPPO Find X9 Ultra",
            description = "Standard lenses, 2x / 6x / 20x in-sensor crops and H = 50 MP RAW single photos " +
                "(H0.6 / H1x / H3x native Quad remosaiced by RawLens, H10x remosaiced by the camera). 1x L = the main camera through camera ID 0, for " +
                "phones where 1x (ID 2) comes out too bright. RAW10, no root needed.",
            models = setOf("CPH2841", "PMA110", "PMA120"),
            lenses = listOf(
                Lens("0.6x", "3", "RAW10", "4096x3072", distortion = ProfileLensDistortion.OPPO_X9U_UW,
                    program = x9uProgram(X9U_EV_WIDE_10X, slow = true)),
                Lens("1x", "2", "RAW10", "4080x3064",
                    program = x9uProgram(X9U_EV_MAIN_3X, slow = true)),
                // Logical camera, beside ID 2: the crop lenses need ID 2 in the list, so replacing it
                // with ID 0 by hand hid 2x (tester 2026-12-16). Size and format stay automatic.
                Lens("1x L", "0",
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                Lens("3x", "4", "RAW10", "4096x3072",
                    program = x9uProgram(X9U_EV_MAIN_3X, slow = true)),
                Lens("10x", "5", "RAW10", "4096x3072",
                    program = x9uProgram(X9U_EV_WIDE_10X, slow = true)),
                // The binned viewfinder + full-size photo output run in vendor session mode 0x8009
                // (refused = the opener's mode-0 fallback). The 3x still's white level is 1023.
                Lens("H0.6", "3", "RAW10", "4096x3072", photo = oppoPhoto(8192, 6144, 5),
                    operatingMode = OPPO_X9U_PHOTO_SESSION, distortion = ProfileLensDistortion.OPPO_X9U_UW,
                    program = x9uProgram(X9U_EV_WIDE_10X)),
                Lens("H1x", "2", "RAW10", "4080x3064", photo = oppoPhoto(8160, 6128, 13),
                    operatingMode = OPPO_X9U_PHOTO_SESSION,
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                Lens("H3x", "4", "RAW10", "4096x3072", white = 1023.0, photo = oppoPhoto(8192, 6144, 8),
                    operatingMode = OPPO_X9U_PHOTO_SESSION,
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                // rawr a3nu 9a5daa8 "Recommended": H10x = camera-remosaiced Bayer (mode 0), better than
                // native Quad mode 25 in CPH2841 comparisons.
                Lens("H10x", "5", "RAW10", "4096x3072", photo = oppoPhoto(8192, 6144, 0, block = 1),
                    operatingMode = OPPO_X9U_PHOTO_SESSION,
                    program = x9uProgram(X9U_EV_WIDE_10X)),
                // rawr in-sensor crops: Quad frames, remosaiced by QuadCrop. RAW10 (rawr RAW16) so
                // the viewfinder remosaics its own unpacked copy.
                Lens("2x", "2", "RAW10", "4080x3064", requestKeys = listOf(OPPO_MODE to 15), quad = true,
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                Lens("6x", "4", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 45), quad = true,
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                Lens("20x", "5", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 9), quad = true,
                    program = x9uProgram(X9U_EV_WIDE_10X)),
                // rawr oppo_x9u_200mp: 200 MP 4x4 photos, stored as 2x2 sums (50 MP).
                Lens("F1x", "2", "RAW10", "4080x3064", photo = oppoPhoto(16320, 12256, null, block = 4),
                    program = x9uProgram(X9U_EV_MAIN_3X)),
                Lens("F3x", "4", "RAW10", "4096x3072", photo = oppoPhoto(16384, 12288, null, block = 4),
                    program = x9uProgram(X9U_EV_MAIN_3X)),
            ),
            previewIntent = true,
            programMeterStrength = X9U_METER_STRENGTH,
        ),
        // Tester's own setup (2026-12-16): binned lenses only, OIS off on all but the ultra-wide.
        Profile(
            id = "oppo_x9u_no_ois",
            name = "OPPO Find X9 Ultra · OIS off",
            description = "Only the ultra-wide and 1x / 3x / 10x with optical stabilisation off (S). " +
                "No in-sensor crops, no 50 MP lenses, automatic RAW size and format.",
            models = setOf("CPH2841", "PMA110", "PMA120"),
            lenses = listOf(
                Lens("0.6x", "3", distortion = ProfileLensDistortion.OPPO_X9U_UW,
                    program = x9uProgram(X9U_EV_WIDE_10X, slow = true)),
                Lens("1x S", "2", entries = OIS_OFF,
                    program = x9uProgram(X9U_EV_MAIN_3X, slow = true)),
                Lens("3x S", "4", entries = OIS_OFF,
                    program = x9uProgram(X9U_EV_MAIN_3X, slow = true)),
                Lens("10x S", "5", entries = OIS_OFF,
                    program = x9uProgram(X9U_EV_WIDE_10X, slow = true)),
            ),
            previewIntent = true,
            programMeterStrength = X9U_METER_STRENGTH,
        ),
        // rawr oppo_x8u (26e9ff1, rechecked 22cbde2). F1x front left out (needs a vertical mirror).
        Profile(
            id = "oppo_x8u",
            name = "OPPO Find X8 Ultra",
            description = "Standard lenses plus 2x / 6x / 12x vendor sensor-mode lenses, RAW10. No root needed.",
            models = setOf("PKJ110", "PKU110"),   // PKU110 = satellite edition
            lenses = listOf(
                Lens("0.6x", "3", "RAW10", "4096x3072"),
                Lens("1x", "2", "RAW10", "4096x3072"),
                Lens("3x", "4", "RAW10", "4096x3072"),
                Lens("5.7x", "5", "RAW10", "4096x3072"),
                Lens("2x", "2", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 5)),
                Lens("6x", "4", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 22)),
                Lens("12x", "5", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 5)),
                Lens("H1x", "0", rawSize = "4096x3072", black = 64.0, white = 1023.0,
                    photo = oppoPhoto(8192, 6144, 32, block = 1, format = android.graphics.ImageFormat.RAW_SENSOR)),
                // 50 MP ultra-wide: sensor mode 17, RAW10 Bayer, the mode runs at 10-15 fps.
                Lens("H0.6", "3", "RAW10", "4096x3072", photo = oppoEngineerPhoto(17, block = 1, order = null,
                    format = android.graphics.ImageFormat.RAW10, minFrameNs = 66_666_667L)),
            ),
        ),
        Profile(
            id = "oppo_x7u",
            name = "OPPO Find X7 Ultra",
            description = "Standard lenses plus H = 50 MP RAW16 single photos of the sensor's own Quad mosaic " +
                "(before any remosaic), remosaiced by RawLens. Telephotos need \"Open camera as\" " +
                "(set to ${OppoNativeFullRes.TELE_PACKAGE} on load when off). No root needed.",
            models = setOf("PHY110", "PHY120"),
            devices = setOf("op565fl1", "op5660l1"),
            callerPackage = OppoNativeFullRes.TELE_PACKAGE,
            lenses = listOf(
                Lens("0.6x", "3"),
                Lens("1x", "2"),
                Lens("3x", "4"),
                Lens("6x", "5"),
                // Sensor modes and Quad colour orders per lens: main / ultra-wide RGGB, 3x GBRG, 6x GRBG.
                Lens("H0.6", "3", photo = oppoEngineerPhoto(16, block = 2, order = 0)),
                Lens("H1x", "2", photo = oppoEngineerPhoto(35, block = 2, order = 0)),
                Lens("H3x", "4", photo = oppoEngineerPhoto(19, block = 2, order = 2)),
                Lens("H6x", "5", photo = oppoEngineerPhoto(17, block = 2, order = 1)),
            ),
            previewIntent = true,
        ),
        Profile(
            id = "poco_f7",
            name = "POCO F7",
            description = "Main camera sensor modes: 1x = 12.5 MP binned, H1x = 50 MP (8192x6144) photos " +
                "beside the live viewfinder (single, or merged LK-R v2/MFSR v2 bursts when a merge engine is on), " +
                "60fps = 4096x2304 at 60 fps (sensor mode 9). HDR+ takes single photos on H1x. " +
                "Main camera only: re-enable the ultra-wide and selfie in the lens picker after loading.",
            models = setOf("25053PCD1G", "25053PCD1I"),
            devices = setOf("onyx"),
            probeNativeQuad = true,
            lenses = listOf(
                Lens("1x", "0", rawSize = "4096x3072"),
                Lens("H1x", "0", rawSize = "4096x3072", photo = pocoPhoto()),
                Lens("60fps", "0", rawSize = "4096x2304", rawPreviewFps = 60),
            ),
        ),
        Profile(
            id = "samsung_s26_ultra",
            name = "Galaxy S26 Ultra",
            description = "Ultra-wide, main, 3x and 5x lenses, and H = 50 MP single photos on the ultra-wide, " +
                "main and 5x.",
            models = galaxy("S948"), devices = setOf("m3q"),
            lenses = listOf(
                galaxyWide("4080x3060"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "3648x2736"),
                galaxyTele("5x", "54", "0/7", "4080x3060"),
                Lens("H0.6", "20/58", rawSize = "4080x3060", photo = samsungPhoto(), companion = SAMSUNG_COMPANION,
                    fallbackId = "0/2"),
                Lens("H1x", "0", rawSize = "4080x3060", photo = samsungMainPhoto()),
                Lens("H5x", "20/54", rawSize = "4080x3060", photo = samsungPhoto(), companion = SAMSUNG_COMPANION,
                    fallbackId = "0/7"),
            ),
        ),
        // rawr Galaxy fork v7.1. Confirmed there: S25 Ultra and S24 Ultra (U models), Z Fold6. The rest carry the
        // same ids and are unverified.
        Profile(
            id = "samsung_s25_ultra",
            name = "Galaxy S25 Ultra",
            description = "Ultra-wide, main, 3x and 5x lenses, and H = 50 MP photos on the ultra-wide, main and 5x.",
            models = galaxy("S938"), devices = setOf("pa3q"),
            lenses = listOf(
                galaxyWide("4080x3060"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                Lens("5x", "20/54", rawSize = "4080x3060", companion = SAMSUNG_COMPANION, fallbackId = "0/7"),
                GALAXY_WIDE_50, GALAXY_MAIN_50, GALAXY_5X_50,
            ),
        ),
        Profile(
            id = "samsung_s24_ultra",
            name = "Galaxy S24 Ultra",
            description = "Ultra-wide, main, 3x and 5x lenses, H = 50 MP photos on the main and 5x, " +
                "L1x = main camera in a continuous 50 MP session.",
            models = galaxy("S928"), devices = setOf("e3q"),
            lenses = listOf(
                galaxyWide("4000x3000"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                galaxyTele("5x", "54", "0/7", "4080x3060"),
                GALAXY_MAIN_50,
                Lens("L1x", "0/5", photo = samsungLivePhoto(), ownKey = true),
                GALAXY_5X_50,
            ),
        ),
        Profile(
            id = "samsung_s23_ultra",
            name = "Galaxy S23 Ultra",
            description = "Ultra-wide, main, 3x and 10x lenses, and H1x = 50 MP photos on the main camera.",
            models = galaxy("S918"),
            lenses = listOf(
                galaxyWide("4000x3000"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                galaxyTele("10x", "54", "0/7", "3648x2736"),
                GALAXY_MAIN_50,
            ),
        ),
        Profile(
            id = "samsung_s22_ultra",
            name = "Galaxy S22 Ultra",
            description = "Ultra-wide, main, 3x and 10x lenses. The 108 MP main has no 50 MP mode.",
            models = galaxy("S908"),
            lenses = listOf(
                galaxyWide("4000x3000"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                galaxyTele("10x", "54", "0/7", "3648x2736"),
            ),
        ),
        Profile(
            id = "samsung_s_fold_50mp",
            name = "Galaxy S / Z Fold4-6",
            description = "Ultra-wide, main and 3x lenses, and H1x = 50 MP photos on the main camera.",
            models = galaxy("S901", "S906", "S911", "S916", "S921", "S926", "S931", "S936", "S942", "S947",
                "F936", "F946", "F956"),
            lenses = listOf(
                Lens("0.6x", "2", rawSize = "4000x3000", fallbackId = "0/2"), GALAXY_MAIN,
                galaxyTele("3x", "6", "0/6", "3648x2736"),
                GALAXY_MAIN_50,
            ),
        ),
        Profile(
            id = "samsung_z_fold7",
            name = "Galaxy Z Fold7",
            description = "Ultra-wide, main and 3x lenses, and H1x = 50 MP photos on the main camera.",
            models = galaxy("F966"),
            lenses = listOf(
                galaxyWide("4000x3000"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                GALAXY_MAIN_50,
            ),
        ),
        Profile(
            id = "samsung_z_fold8_ultra",
            name = "Galaxy Z Fold8 Ultra",
            description = "Ultra-wide, main and 3x lenses, and H = 50 MP photos on the ultra-wide and main.",
            models = galaxy("F976"),
            lenses = listOf(
                galaxyWide("4080x3060"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                GALAXY_WIDE_50, GALAXY_MAIN_50,
            ),
        ),
        Profile(
            id = "samsung_z_fold8",
            name = "Galaxy Z Fold8",
            description = "Ultra-wide and main lenses, and H = 50 MP photos on both.",
            models = galaxy("F971"),
            lenses = listOf(galaxyWide("4080x3060"), GALAXY_MAIN, GALAXY_WIDE_50, GALAXY_MAIN_50),
        ),
        // rawr utalpt fork 13f4868 xiaomi_17_ultra v3 (verified on 25128PNA1G there). Left out: 50>25 "half"
        // outputs, LOFIC (custom stream layout), front mirror, phase fit.
        Profile(
            id = "xiaomi_17_ultra",
            name = "Xiaomi 17 Ultra",
            description = "Standard lenses, D = DCG/DSG 14-bit sensor modes, H = 50 MP photos (Q = native Quad, " +
                "remosaiced by RawLens), IZ = in-sensor zoom, F4.3 = 200 MP tele saved at 50 MP.",
            models = setOf("25128PNA1G", "25128PNA1C", "2512BPNDAG", "2512BPNDAC", "2512BPNDAI"),
            devices = setOf("nezha"),
            lenses = listOf(
                Lens("0.6x", "3"),
                Lens("0.6D", "3", entries = listOf(xiaomiMode(3))),
                Lens("H0.6", "3", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = true)),
                Lens("1x", "2"),
                Lens("1xD", "2", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(4))),
                Lens("H1x", "2", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = true)),
                Lens("H1xQ", "2", rawSize = "4096x3072",
                    photo = xiaomiPhoto(8192, 6144, 11, remosaic = true, block = 2)),
                Lens("1xIZ", "2", rawSize = "4096x3072", quad = true, entries = listOf(xiaomiMode(2))),
                Lens("4.3x", "4", entries = XIAOMI_17U_TELE),
                Lens("4.3D", "4", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(6)) + XIAOMI_17U_TELE),
                Lens("H4.3", "4", rawSize = "4080x3072", entries = XIAOMI_17U_TELE,
                    photo = xiaomiPhoto(8160, 6144, 1, remosaic = false)),
                Lens("H4.3Q", "4", rawSize = "4080x3072", entries = XIAOMI_17U_TELE,
                    photo = xiaomiPhoto(8160, 6144, 2, remosaic = false, block = 2)),
                Lens("F4.3", "4", "RAW10", "4080x3072", black = 64.0, white = 1023.0, operatingMode = 36868,
                    companion = XIAOMI_17U_200_COMPANION,
                    entries = XIAOMI_17U_TELE + VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "0"),
                    photo = xiaomiPhoto(16320, 12288, null, remosaic = true, block = 4,
                        format = android.graphics.ImageFormat.RAW10)),
                Lens("4.3IZ", "4", quad = true, entries = listOf(xiaomiMode(9)) + XIAOMI_17U_TELE),
                Lens("SELF", "1", "RAW10"),
                Lens("SELFD", "1", rawSize = "4096x2304", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(3))),
            ),
        ),
        // Modes from the RawLens Probe run and sensor files of 2026-12-23. The main sensor (LYT-900) obeys current_mode
        // only through logical camera 0; opened as camera 2 it stays in its normal mode.
        Profile(
            id = "xiaomi_14_ultra",
            name = "Xiaomi 14 Ultra",
            description = "Standard lenses, H = 50 MP photos, 1xD = finer 14-bit RAW, 1xD+ = finest 14-bit RAW in 16:9, " +
                "2x = in-sensor zoom, H5xB = 50 MP on 5x a second way. The extra lenses are new and still being tested.",
            models = setOf("24030PN60G", "24031PN0DC"),
            devices = setOf("aurora"),
            lenses = listOf(
                Lens("0.5x", "3"),
                Lens("1x", "0"),
                Lens("3.2x", "4"),
                Lens("5x", "5"),
                Lens("1xD", "0", rawSize = "4096x3072", entries = auroraMode(7)),
                Lens("1xD+", "0", rawSize = "4096x2304", entries = auroraMode(23)),
                Lens("2x", "0", rawSize = "4096x3072", quad = true, quadCheck = true, entries = auroraMode(6)),
                Lens("H0.5", "3", rawSize = "4096x3072", photo = auroraPhoto()),
                Lens("H1x", "2", rawSize = "4096x3072", photo = auroraPhoto()),
                Lens("H3.2", "4", rawSize = "4096x3072", photo = auroraPhoto()),
                Lens("H5x", "5", rawSize = "4096x3072", photo = auroraPhoto()),
                Lens("H5xB", "5", rawSize = "4096x3072", photo = auroraSuperHd()),
            ),
        ),
        // rawr utalpt fork 13f4868 xiaomi_15_ultra v1. Left out: live 50 MP viewfinder lenses (highResLive), the
        // 23 mm DCG4 (512 padded rows, needs edge crop), 50>25 "half" output, phase fit.
        Profile(
            id = "xiaomi_15_ultra",
            name = "Xiaomi 15 Ultra",
            description = "14 / 23 / 69 / 95 mm, H23 = 50 MP photos, F95 = 200 MP tele photos (Q = native Quad), " +
                "D95 = DCG HDR tele, IZ = 46 / 200 / 380 mm in-sensor zoom.",
            models = setOf("25010PN30G", "25010PN30I", "25010PN30C"),
            devices = setOf("xuanyuan"),
            lenses = listOf(
                Lens("14mm", "3", "RAW10", "4096x3072"),
                Lens("23mm", "2", "RAW10", "4096x3072"),
                Lens("H23", "2", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = false)),
                Lens("46IZ", "2", "RAW10", "4096x3072", entries = listOf(xiaomiMode(3))),
                Lens("69mm", "4", "RAW10", "4096x3072"),
                Lens("95mm", "5", "RAW10", "4080x3072"),
                Lens("F95", "5", "RAW10", "4080x3072", operatingMode = 36868, companion = XIAOMI_17U_200_COMPANION,
                    photo = xiaomiPhoto(16320, 12288, 1, remosaic = false, format = android.graphics.ImageFormat.RAW10)),
                Lens("F95Q", "5", "RAW10", "4080x3072", operatingMode = 36868, companion = XIAOMI_17U_200_COMPANION,
                    photo = xiaomiPhoto(16320, 12288, null, remosaic = false, block = 2,
                        format = android.graphics.ImageFormat.RAW10)),
                Lens("D95", "5", rawSize = "4080x3072", rawPreviewFps = 30, entries = listOf(
                    xiaomiMode(10),
                    VendorKeyEntry("org.quic.camera.hdrfeaturemode.HDRFeatureMode", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
                    VendorKeyEntry("org.quic.camera.hdrfeaturemode.NumberOfExpFrames", VendorKeyType.INT, VendorKeyScope.REQUEST, "2"),
                    VendorKeyEntry("com.qti.chi.rawcbinfo.IdealRaw", VendorKeyType.BYTE_ARRAY, VendorKeyScope.REQUEST, "1,0,0,0,0,0,0,0"),
                    VendorKeyEntry("com.qti.chi.rawcbinfo.RawSize", VendorKeyType.BYTE_ARRAY, VendorKeyScope.REQUEST, "240,15,0,0,0,12,0,0"),
                )),
                Lens("200IZ", "5", "RAW10", "4080x3072", entries = listOf(xiaomiMode(38))),
                Lens("380IZ", "5", "RAW10", "4080x3072", entries = listOf(xiaomiMode(39))),
                Lens("SELF", "1", "RAW10", "3264x2448"),
            ),
        ),
        // rawr utalpt fork 13f4868 xiaomi_15 v6. Left out: 23 mm DCG (512 padded rows), 59 mm ISZ (needs a CFA
        // override), front mirror.
        Profile(
            id = "xiaomi_15",
            name = "Xiaomi 15",
            description = "14 / 23 / 59 mm and front, H = 50 MP photos (H14 native Quad), H32 = 32 MP front photos.",
            models = setOf("24129PN74G", "24129PN74I", "24129PN74C"),
            devices = setOf("dada"),
            lenses = listOf(
                Lens("14mm", "3", "RAW10", "4080x3072"),
                Lens("H14", "3", rawPreviewFps = 10,
                    photo = xiaomiPhoto(8160, 6144, 0, remosaic = false, block = 2, useCase = false)),
                Lens("23mm", "2", "RAW10", "4096x3072"),
                Lens("H23", "2", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = false)),
                Lens("59mm", "0/4", "RAW10", "4096x3072"),
                Lens("H59", "4", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = true)),
                Lens("SELF", "1", "RAW10", "3264x2448"),
                Lens("H32", "1", rawSize = "3264x2448", photo = xiaomiPhoto(6528, 4896, 0, remosaic = true)),
            ),
        ),
    )

    /** Companion stream of the profile lens behind settings key [key] on this route. */
    fun companion(cameraId: String?, key: String?, model: String = Build.MODEL): PrivateStream? {
        val own = matching(model).flatMap(::plans).firstOrNull { (lens, k) -> k == key && lens.cameraId == cameraId }?.first
        return if (own != null) own.companion else stored(cameraId, key)?.companion
    }

    /** The lens behind [key] as its imported or found recipe describes it; null = an ordinary lens. */
    private fun stored(cameraId: String?, key: String?): Lens? {
        val recipe = LensRecipe.stored[key ?: return null] ?: return null
        return Lens(key.removePrefix(VirtualLens.READOUT_PREFIX), cameraId ?: return null, photo = recipe.photo, quad = recipe.quad,
            quadCheck = recipe.quadCheck, companion = recipe.companion, distortion = recipe.distortion)
    }

    /** What a lens profile ZIP must carry for the lens behind [key], when this phone's own profiles know it. */
    fun recipe(cameraId: String, key: String, model: String = Build.MODEL, device: String? = Build.DEVICE): LensRecipe? {
        val profiles = matching(model, device)
        val lens = profiles.flatMap(::plans).firstOrNull { (lens, k) -> k == key && lens.cameraId == cameraId }?.first
            ?: profiles.firstNotNullOfOrNull { p ->
                nativeQuadLens(p)?.takeIf { it.cameraId == cameraId && VirtualLens.settingsKeyOf(virtualId(p, it)) == key } }
            ?: return null
        return LensRecipe(lens.photo, lens.quad, lens.quadCheck, lens.companion, lens.distortion).takeIf { it.needed }
    }

    /**
     * [profile] with only routes this phone lists: its own ids when all are there, else every lens on its
     * [Lens.fallbackId] (one set, so [plans] stays at two), without those that are still missing.
     */
    fun resolve(profile: Profile, available: (String) -> Boolean): Profile {
        if (profile.lenses.none { it.fallbackId != null } || profile.lenses.all { available(it.cameraId) }) return profile
        val lenses = fallback(profile).lenses.filter { available(it.cameraId) }
        return if (lenses.isEmpty()) profile else profile.copy(lenses = lenses)
    }

    /** The companion stream belongs to the hidden logical camera; logical 0's lenses run RAW-only as without a profile. */
    private fun fallback(profile: Profile) = profile.copy(lenses = profile.lenses.map { lens ->
        lens.fallbackId?.let { lens.copy(cameraId = it, fallbackId = null, companion = null) } ?: lens
    })

    /** [plan] of the profile and of its fallback routes: which one was loaded is told by route and key. */
    fun plans(profile: Profile): List<Pair<Lens, String>> =
        if (profile.lenses.none { it.fallbackId != null }) plan(profile) else plan(profile) + plan(fallback(profile))

    /** Camera2 knows this route: a camera ID, or a physical camera of a logical one. */
    fun routeListed(context: Context, id: String): Boolean {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
        // Unknown ids throw anything from IllegalArgumentException to vendor RuntimeExceptions.
        val logical = runCatching { manager.getCameraCharacteristics(id.substringBefore('/')) }.getOrNull() ?: return false
        return '/' !in id || id.substringAfter('/') in logical.physicalCameraIds
    }

    private const val OPPO_MODE = "com.oplus.engineercamera.agingtest.mode.select"

    /** Profiles made for this phone model, or for its device codename when given. */
    fun matching(model: String = Build.MODEL, device: String? = Build.DEVICE): List<Profile> =
        all.filter { model.trim() in it.models || device?.trim()?.lowercase() in it.devices }

    /** The mode-selected stream can be absent from the default Camera2 map. */
    fun vivoUltraStream(
        cameraId: String?, key: String?, vendor: VendorKeyProfile, model: String = Build.MODEL
    ): Lens? {
        val profile = matching(model).firstOrNull { it.id == "vivo_x300_ultra" } ?: return null
        return plan(profile).firstOrNull { (lens, profileKey) ->
            lens.cameraId == cameraId && profileKey == key && vendor.sessionEntries().any {
                it.name == FORCE_MODE && it.type == VendorKeyType.INT &&
                    it.value.trim().toIntOrNull() == lens.sessionKeys.singleOrNull()?.second && lens.sessionKeys.isNotEmpty()
            }
        }?.first
    }

    /**
     * Full-size lens for a route: the profile's own H/F lens, or the one a plain
     * [customSize] on the same camera asks for (its keys then come along by themselves).
     */
    fun photoLens(
        cameraId: String?, key: String?, customSize: String?, model: String = Build.MODEL, device: String? = Build.DEVICE
    ): Lens? {
        val lenses = matching(model, device).flatMap(::plans).filter { (lens, _) -> lens.photo != null && lens.cameraId == cameraId }
        lenses.firstOrNull { it.second == key }?.let { return it.first }
        // The native-Quad twin added by a successful probe: not in the static plan.
        matching(model, device).firstNotNullOfOrNull { profile ->
            nativeQuadLens(profile)?.takeIf {
                it.cameraId == cameraId && VirtualLens.settingsKeyOf(virtualId(profile, it)) == key
            }
        }?.let { return it }
        stored(cameraId, key)?.takeIf { it.photo != null }?.let { return it }
        val (w, h) = customSize?.split('x')?.mapNotNull(String::toLongOrNull)?.takeIf { it.size == 2 } ?: return null
        return lenses.map { it.first }.firstOrNull { lens ->
            val pixels = lens.photo!!.width.toLong() * lens.photo.height
            w * h in pixels * 9 / 10..pixels * 11 / 10
        }
    }

    /** A matching profile asks for the PREVIEW capture intent on live RAW requests ([Profile.previewIntent]). */
    fun previewIntent(model: String = Build.MODEL): Boolean = matching(model).any { it.previewIntent }

    /** See [Profile.programMeterStrength]; 1 on every phone without its own value. */
    fun programMeterStrength(model: String? = Build.MODEL): Float =
        model?.let { m -> matching(m).minOfOrNull { it.programMeterStrength } } ?: 1f

    /** See [Profile.templateOis]. */
    fun templateOis(model: String = Build.MODEL): Boolean = matching(model).any { it.templateOis }

    /** The profile's Quad crop lens on this route, if any. */
    fun quadLens(cameraId: String?, key: String?, model: String = Build.MODEL): Lens? =
        (matching(model).flatMap(::plans).firstOrNull { (lens, k) -> lens.cameraId == cameraId && k == key }?.first
            ?: stored(cameraId, key))?.takeIf { it.quad }

    /**
     * Settings key per lens: the first lens on a camera ID uses the route
     * itself, later ones a profile virtual lens on it. Pure, unit-tested.
     */
    fun plan(profile: Profile): List<Pair<Lens, String>> {
        val seen = mutableSetOf<String>()
        return profile.lenses.map { lens ->
            val key = if (!lens.ownKey && seen.add(lens.cameraId)) lens.cameraId
                else VirtualLens.settingsKeyOf(virtualId(profile, lens))
            lens to key
        }
    }

    fun virtualId(profile: Profile, lens: Lens) = "$VIRTUAL_PREFIX${profile.id}_${lens.name}"

    /**
     * The no-remosaic twin of [profile]'s first photo lens: sensor-mode row 1 (the dump's second
     * 8192x6144 row), no remosaic key, native Quad samples (block 2, app remosaics). Exists only
     * as a probe target until [NativeQuadProbe] proves the row delivers Quad mosaic; [apply]
     * deletes it with the other profile virtuals and the load-time probe re-adds it on success.
     */
    fun nativeQuadLens(profile: Profile): Lens? {
        val base = profile.lenses.firstOrNull { it.photo != null } ?: return null
        val photo = base.photo!!.copy(
            block = 2,
            stillEntries = listOf(
                VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY,
                    VendorKeyScope.REQUEST, "1"),
            ),
        )
        return base.copy(name = (base.name + "Q").take(5), photo = photo)
    }

    /** Persists the probed native-Quad lens as a virtual lens on its base route. Caller reloads. */
    fun applyNativeQuadLens(context: Context, profile: Profile) {
        val lens = nativeQuadLens(profile) ?: return
        val key = VirtualLens.settingsKeyOf(virtualId(profile, lens))
        VirtualLensStore(context).save(VirtualLens(virtualId(profile, lens), lens.cameraId,
            zoom = lens.name.take(VirtualLens.MAX_ZOOM), tag = "",
            description = "${profile.name} · ${lens.name} (50 MP without remosaic)"))
        RawSizePreferenceStore(context).set(key, lens.rawSize)
        RawFormatPreferenceStore(context).set(key, lens.rawFormat)
        VendorKeyStore(context).clear(key)
        val levels = DngMetadataOverrideStore(context)
        val current = levels.get(key)
        levels.save(key, current.copy(
            blackLevels = lens.black?.let { b -> List(4) { b } },
            whiteLevel = lens.white,
        ))
    }

    /** Writes [profile] into the lens stores. The caller reloads the camera. */
    fun apply(context: Context, profile: Profile) {
        val virtuals = VirtualLensStore(context)
        virtuals.all().filter { it.id.startsWith(VIRTUAL_PREFIX) }.forEach { virtuals.delete(it.id) }
        val vendor = VendorKeyStore(context)
        val sizes = RawSizePreferenceStore(context)
        val formats = RawFormatPreferenceStore(context)
        val levels = DngMetadataOverrideStore(context)
        val names = LensListStore(context)
        val programs = ProgramAeProfileStore(context)
        plan(profile).forEach { (lens, key) ->
            lens.program?.let {
                if (seedsProgram(if (programs.hasProfile(key)) programs.get(key) else null)) programs.save(key, it)
            }
            if (key == lens.cameraId) virtuals.forgetRecipe(key)
            if (key != lens.cameraId) {
                virtuals.save(VirtualLens(virtualId(profile, lens), lens.cameraId,
                    zoom = lens.name.take(VirtualLens.MAX_ZOOM), tag = "",
                    description = "${profile.name} · ${lens.name}"))
            } else {
                names.setName(lens.cameraId, lens.name)
            }
            sizes.set(key, lens.rawSize)
            formats.set(key, lens.rawFormat)
            if (lens.sessionKeys.isEmpty() && lens.requestKeys.isEmpty() && lens.entries.isEmpty() &&
                lens.rawPreviewFps == 0 && lens.operatingMode == 0) vendor.clear(key)
            else vendor.save(key, VendorKeyProfile(lens.sessionKeys.map { (tag, value) ->
                VendorKeyEntry(tag, VendorKeyType.INT, VendorKeyScope.SESSION, value.toString())
            } + lens.requestKeys.map { (tag, value) ->
                VendorKeyEntry(tag, VendorKeyType.INT, VendorKeyScope.REQUEST, value.toString())
            } + lens.entries, operatingMode = lens.operatingMode, rawPreviewFps = lens.rawPreviewFps))
            val current = levels.get(key)
            levels.save(key, current.copy(
                blackLevels = lens.black?.let { b -> List(4) { b } },
                whiteLevel = lens.white,
            ))
        }
        profile.callerPackage?.let { if (PackageSpoof.packageName(context).isEmpty()) PackageSpoof.setPackageName(context, it) }
        val routes = profile.lenses.map { it.cameraId }.distinct()
        names.setOrder(routes)
        context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putStringSet(MainActivity.KEY_SELECTED_LENSES, routes.toSet())
            .putBoolean(MainActivity.KEY_LENS_SETUP_COMPLETE, true)
            .apply()
    }
}
