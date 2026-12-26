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
        /** Last Android version (API level) this lens is for; see [matching]. */
        val maxSdk: Int = Int.MAX_VALUE,
        /** The phone does not list [rawSize]: it goes in as a custom reader size, and only for photos (see [unlistedSize]). */
        val unlistedSize: Boolean = false,
        /** Rows of a photo that hold a picture when the camera leaves the last ones empty; 0 = all. See [validRows]. */
        val rows: Int = 0,
        /** Sensor mode of the recorders alone; viewfinder and photos keep the normal one. */
        val video: SensorVideoMode? = null,
        /** Highest ISO this sensor mode really has, below what the phone lists for the camera; 0 = as listed. */
        val isoMax: Int = 0,
        /** Photos are asked for like viewfinder frames (preview template, same frame rate), not with the still template. */
        val photoLikeView: Boolean = false,
    )

    /** Own file: a lens profile ZIP carries them too ([LensRecipe]). */
    typealias PrivateStream = LensStream
    typealias Photo = LensPhoto

    /** For phones that do not measure the light while RAW runs alone (Sharp, vivo X100 Ultra). */
    private val RUNNING_PREVIEW = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888, running = true)

    private fun x300Photo(width: Int, height: Int) = Photo(width, height, separateSession = false,
        keys = listOf(
            (if (width > 10000) "vivo.control.ultra_highresolution" else "vivo.control.ai_highresolution") to 1,
            "vivo.control.is_ProRaw_on" to 2,
            "vivo.control.is_pro_mode" to 1,
            "vivo.control.scenery.subfunction" to 5),
        stillKeys = listOf("com.vivo.current_ui_module" to 74),
        buffers = if (width > 10000) 2 else 4)

    /**
     * X300 Pro front 50 MP as RawLens Probe got it (1.28, 2026-12-24): vivo's permission, the photo alone in its session, no mode
     * key. The frame is the sensor's own Quad mosaic. The X300 Ultra keys gave no frame there.
     */
    private fun vivoFrontPhoto() = Photo(8160, 6144, separateSession = true, buffers = 2, block = 2, vivoStill = false, vivoIds = true,
        holdFocus = true, vendorUsage = true, leadFrame = true, onLogicalRequest = true)

    /**
     * X300 Pro rear 50 MP as RawLens Probe 2.00 got it (2026-12-26): the photo request of vivo's own camera, 3 of 3 photos on main and
     * tele, already plain Bayer. `currentModeEx`, which vivo sends too, is not known to other apps. The preview before
     * the photo decides: above ISO 500 it comes out as 12 MP, so [JpegBeside.lowIsoPreview].
     */
    private fun vivoRearPhoto(width: Int) = Photo(width, 6144, separateSession = true, vivoStill = false, vivoIds = true, binnedGuard = true,
        preview = PrivateStream(1440, 1080, 0L, android.graphics.ImageFormat.YUV_420_888), settleMs = 2500L, jpegBeside = true, burstInSession = true,
        stillEntries = listOf("com.vivo.current_ui_module" to "16", "vivo.control.streamsUsage" to "2,1,0", "vivo.control.session.uiSwitch_state" to "0",
            "vivo.control.ai_highresolution" to "1", "vivo.control.advance_fullsize" to "1", "vivo.control.is_pro_mode" to "1",
            "vivo.control.isCapture" to "0", "vivo.control.echo.mode" to "1").flatMap { (name, value) -> VendorKeyScope.entries.map {
                VendorKeyEntry(name, if (',' in value) VendorKeyType.INT_ARRAY else VendorKeyType.INT, it, value) } })

    /** X100 Ultra photos as RawLens Probe 1.89 got them (2026-12-26): vivo's permission, the photo alone in its session, the sensor mode by number. */
    private fun x100Photo(width: Int, height: Int, mode: Int, block: Int = 1, levels: Pair<Int, Int>? = null) =
        Photo(width, height, separateSession = true, buffers = 2, block = block, vivoStill = false, vivoIds = true, stillEntries = vivoMode(mode),
            binnedGuard = block == 1 && levels == null, holdFocus = true, vendorUsage = true, leadFrame = true, onLogicalRequest = true, levels = levels)

    /**
     * X100 Pro 50 MP as RawLens Probe 1.89 got it (2026-12-26), always with vivo's permission: ultra-wide and tele alone in their
     * session, the sensor's own Quad mosaic, the tele only with MediaTek's full-size keys; the main camera beside a small preview, plain Bayer.
     */
    private fun x100ProQuad(width: Int, height: Int, camera: Int? = null) = Photo(width, height, separateSession = true, buffers = 2, block = 2,
        vivoStill = false, vivoIds = true, holdFocus = true, vendorUsage = true, leadFrame = true, onLogicalRequest = true,
        stillEntries = if (camera == null) emptyList() else listOf(
            VendorKeyEntry("com.mediatek.seamlessfeature.configCellFullSensorIds", VendorKeyType.INT_ARRAY, VendorKeyScope.SESSION, "$camera"),
            VendorKeyEntry("com.mediatek.seamlessfeature.configCellFullSensorIds", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "$camera"),
            VendorKeyEntry("com.mediatek.control.capture.remosaicenable", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "1")))
    private fun x100ProMain() = Photo(8192, 6144, separateSession = true, buffers = 2, vivoStill = false, vivoIds = true, binnedGuard = true,
        preview = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888), settleMs = 1200L, holdFocus = true, vendorUsage = true,
        onLogicalRequest = true, plainPreview = true)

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

    /** OnePlus 13 sensor mode as RawLens Probe reached it without crashing the camera service: with the OPLUS SDK camera keys. */
    private fun dodgeMode(mode: Int) = listOf(
        VendorKeyEntry(OPPO_MODE, VendorKeyType.INT, VendorKeyScope.SESSION, "$mode"),
        VendorKeyEntry(OPPO_MODE, VendorKeyType.INT, VendorKeyScope.REQUEST, "$mode"),
        VendorKeyEntry("com.oplus.is.sdk.camera.package", VendorKeyType.BYTE, VendorKeyScope.SESSION, "1"),
        VendorKeyEntry("com.oplus.is.from.extension", VendorKeyType.INT, VendorKeyScope.SESSION, "1"))

    /** A listed RAW size at 60 fps through the plain Qualcomm mode key (OnePlus 13, Galaxy S26 Ultra ultra-wide). */
    private fun qualcomm60(name: String, id: String, mode: Int, size: String) = Lens(name, id, rawSize = size, rawPreviewFps = 60,
        entries = VendorKeyScope.entries.map { VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, it, "$mode") })

    /**
     * OnePlus 13 full-size photo, the probe's own recipe. [mode] null = no key, one photo beside a small preview (main through
     * camera 0, front); that way fills only a quarter on the ultra-wide and tele, which need [mode] and the photo alone.
     */
    private fun dodgePhoto(width: Int, height: Int, mode: Int? = null, block: Int = 1, order: Int? = null) =
        Photo(width, height, separateSession = true, buffers = 2, block = block, colourOrder = order, vivoStill = false,
            binnedGuard = block == 1, holdFocus = true, vendorUsage = true, onLogicalRequest = true, leadFrame = mode != null,
            preview = if (mode == null) PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888) else null,
            settleMs = if (mode == null) 1200L else 0L, stillEntries = mode?.let(::dodgeMode).orEmpty())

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
     * Xiaomi 15: a small stream beside the RAW viewfinder of cameras 2, 3 and 4. Opened directly, they refuse RAW alone with a
     * ColorOS system (PLZ110 build, RawLens Probe 1.66 and 1.70, 2026-12-25); camera 1 and the routes through camera 0 do not.
     */
    private val DADA_PREVIEW = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888)

    /**
     * Xiaomi 15 full size as the probe got it from cameras 1, 2 and 4: a session of its own beside a small preview, Bayer.
     * [idle]: that preview is only configured, never started. On the fixed-focus cameras (1 and 3) it hangs, and the viewfinder then
     * needs 5 s to come back; idle it is back in 0.03-0.07 s (RawLens Probe 1.87, 3 of 3 photos on both, 2026-12-25).
     */
    private fun dadaPhoto(width: Int, height: Int, idle: Boolean = false) = Photo(width, height, separateSession = true, buffers = 2, vivoStill = false,
        binnedGuard = true, useCase = XIAOMI_FULL_RES_RAW_USE_CASE, preview = DADA_PREVIEW.takeIf { !idle }, idleStream = DADA_PREVIEW.takeIf { idle }, settleMs = 1200L, holdFocus = true, vendorUsage = true,
        stillEntries = listOf(
            VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "0"),
            VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"), XIAOMI_CLIENT))

    /**
     * Xiaomi 15 ultra-wide, 50 MP: a session of its own at 10 fps beside a small preview that is never started, see [dadaPhoto]. RawLens Probe 1.66 on one phone
     * (2026-12-25): a full 8160x6144 frame in 2x2 colour blocks; beside the normal RAW, as rawr takes it, the session was refused.
     */
    private fun dadaWidePhoto() = Photo(8160, 6144, separateSession = true, buffers = 2, block = 2, vivoStill = false,
        idleStream = DADA_PREVIEW, settleMs = 1200L, holdFocus = true,
        minFrameNs = 100_000_000L, vendorUsage = true,
        stillEntries = listOf(VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "0")))

    /**
     * Xiaomi 14 Ultra 50 MP as Xiaomi's own ManualSuperHD session, from the rawr X14U fork (apos-fandango/rawr-xiaomi14u and a
     * tester's 5x profile, 2026-12-15). RawLens Probe on HyperOS 4 (Android 17, 2026-12-24): full 8192x6144 frames on all four rear
     * lenses, also as a running stream ([fps] 22 on the main, 12 on 0.5x and 3.2x, 15 on 5x), codes from 1024 although the phone
     * names 64 and 1023 on all but the main. The older way (photo alone, remosaic key on the still) fills only a quarter there.
     */
    private fun auroraPhoto(fps: Int, levels: Pair<Int, Int>? = 1024 to 16383, lead: Int = 4) = Photo(8192, 6144, separateSession = true, buffers = 3, vivoStill = false,
        binnedGuard = true, holdFocus = true, vendorUsage = true, cpuUsage = true, leadFrames = lead, burstInSession = true,
        useCase = 65540L, sessionMode = 36871, minFrameNs = 1_000_000_000L / fps + 1, settleMs = 500L, levels = levels,
        idleStream = PrivateStream(1440, 1080, 0L, android.graphics.ImageFormat.YUV_420_888),
        stillEntries = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map {
            VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, it, "1") } + XIAOMI_CLIENT)

    /**
     * The way before HyperOS 4: the full-size RAW alone, remosaic key on the still, single shots. RawLens Probe saw the full-size
     * sensor mode with it on Android 14 and 16, but did not check yet whether the picture was full. Kept there as H...B lenses,
     * because there [auroraPhoto] is known from the fork's 5x only. A quarter picture is saved as 12 MP by the guard.
     */
    private fun auroraOldPhoto() = Photo(8192, 6144, separateSession = true, buffers = 2, vivoStill = false,
        binnedGuard = true, holdFocus = true, vendorUsage = true, leadFrame = true,
        stillEntries = listOf(VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"), XIAOMI_CLIENT))

    /** The probe sent this with every 14 Ultra mode that worked. */
    private val XIAOMI_CLIENT = VendorKeyEntry("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING, VendorKeyScope.SESSION,
        "com.android.camera")
    private fun auroraMode(mode: Int) = VendorKeyScope.entries.map {
        VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, it, "$mode") } + XIAOMI_CLIENT

    /** Sent after the app's own OIS mode, so it wins on every request of the lens. */
    private val OIS_OFF = listOf(VendorKeyEntry("android.lens.opticalStabilizationMode",
        VendorKeyType.INT, VendorKeyScope.REQUEST, "0"))

    /**
     * Xiaomi 15 main sensor, mode 20 (the driver calls it DCGCOMBINE): 14-bit codes in steps of 1 at 30 fps, RawLens Probe on a
     * dada with a ported ROM, 2026-12-24. Only session 0x9203 on camera 0 gives frames, and only at the normal size: the
     * 4096x2560 picture sits on top, the rows below stay empty (rawr says the same). The levels are not measured: they are those
     * of the other 14-bit modes of Xiaomi phones, and fit the partner mode 19 (steps of 16 = 10-bit codes with black 64 x 16).
     */
    private fun dadaDcgPhoto() = Photo(4096, 3072, separateSession = true, buffers = 3, vivoStill = false, holdFocus = true,
        cpuUsage = true, leadFrames = 4, burstInSession = true, sessionMode = 0x9203, rows = 2560, levels = 1024 to 16383,
        stillEntries = auroraMode(20))

    /**
     * Xiaomi 15 Ultra main sensor, 14-bit DCG (mode 24) as in the rawr utalpt fork (81abc61b, tested there on a 15 Ultra): camera
     * 2 opened directly, session 0x9203, the mode on requests only, levels 1023 / 16383, the last 512 rows empty. RawLens Probe
     * 1.33 had asked for it on cameras 0 and 0/2 only, where the session is refused.
     */
    private fun xuanyuanDcgPhoto() = Photo(4096, 3072, separateSession = true, buffers = 3, vivoStill = false, holdFocus = true,
        cpuUsage = true, leadFrames = 4, burstInSession = true, sessionMode = 0x9203, rows = 2560, levels = 1023 to 16383,
        stillEntries = listOf(xiaomiMode(24)))

    /**
     * Xiaomi 15 Ultra tele, 50 MP in the corner of a 200 MP buffer (same fork, c7d4f2d4 and 0ae8f0e0, tested there on a
     * 25010PN30G): Bayer with sensor mode key 1, the sensor's own Quad without it. Its photo buffers have usage 0x100003.
     */
    private fun xuanyuanTelePhoto(quad: Boolean) = xiaomiPhoto(16320, 12288, if (quad) null else 1, remosaic = false,
        block = if (quad) 2 else 1, format = android.graphics.ImageFormat.RAW10).copy(cornerHalf = true, vendorUsage = true, cpuUsage = true)

    private fun motoMode(mode: Int) = VendorKeyScope.entries.map {
        VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, it, "$mode") }

    /** Honor Magic8 Pro 2x crop (sensor mode 3), with the keys it was seen working with on the main and tele camera. */
    private val HONOR_ZOOM_2X = motoMode(3) + listOf(
        VendorKeyEntry("org.quic.camera.hdrfeaturemode.HDRFeatureMode", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
        VendorKeyEntry("org.quic.camera.hdrfeaturemode.NumberOfExpFrames", VendorKeyType.INT, VendorKeyScope.REQUEST, "2"))

    /**
     * Motorola Signature 14-bit DCG (sensor mode 4), RawLens Probe runs of 2026-12-24. The HAL only allows mode 4 in a session
     * made for its 14-bit pair 3 + 4, and an 8000x6000 RAW output alone makes one; the 4000x3000 frame then sits packed in the
     * first quarter. The phone names black 1023 and white 1023 there; measured are 64 and 15408 (= 959 * 16 + 64). In the dark
     * it was about 4x less noisy than the normal mode at ISO 143. An ordinary 4000x3000 session crashes with this key.
     */
    private fun motoDcgPhoto() = Photo(8000, 6000, separateSession = true, buffers = 3, vivoStill = false,
        holdFocus = true, vendorUsage = true, leadFrames = 4, packedHalf = true, levels = 64 to 15408, stillEntries = motoMode(4),
        burstInSession = true)

    /**
     * 14-bit DCG video, 16:9 at 60 fps (sensor mode 8), RawLens Probe video test of 2026-12-24: beside a 1080p encoder stream the
     * phone starts in mode 7, then mode 8 fills 2252 of 3000 rows with plain Bayer in the same levels as mode 4.
     */
    private val MOTO_DCG_VIDEO = SensorVideoMode(4000, 3000, rows = 2252, fps = 60, mode = 8, partners = setOf(7), black = 64, white = 15408)

    /**
     * 14-bit DCG video of the whole sensor, 4:3 at 30 fps: mode 4 of [motoDcgPhoto] as a running stream. RawLens Probe 1.99 recorded 20 s,
     * 600 of 600 frames (2026-12-26).
     */
    private val MOTO_DCG_FULL_VIDEO = SensorVideoMode(4000, 3000, rows = 3000, fps = 30, mode = 4, partners = setOf(3), black = 64, white = 15408, packed = true)

    /** 36 MP, 16:9 (sensor mode 9): Qualcomm picks the mode from the session type, only with a video stream beside it. */
    private fun motoWidePhoto() = Photo(8000, 4500, separateSession = true, buffers = 2, vivoStill = false, binnedGuard = true,
        holdFocus = true, vendorUsage = true, sessionMode = 0xa0000, settleMs = 1200L, onLogicalRequest = true, burstInSession = true,
        preview = PrivateStream(1920, 1080, 0L, videoEncode = true))

    /**
     * Full sensor, 4:3 (sensor mode 0), 48 MP on the main and 50 MP on the tele: Motorola's own remosaic key on the photo beside
     * a small preview, no root (RawLens Probe 1.59 on an unrooted phone, 2026-12-25). Plain Bayer in the normal levels, buffer
     * full, three photos in one session. Works as long as nothing has sent com.lenovo.moto.in_sensor_crop.enable 1 since the camera
     * service started: after that both cameras fill only a quarter, and a 0 does not undo it (RawLens Probe 2.04 on a phone restarted
     * minutes before, 2026-12-26). So no lens here may send it. Motorola's own camera most likely does, already at 1x: after a restart
     * all lenses worked, after a stock photo at 1x these two filled a quarter (2.06, same day). See [blockedUntilRestart].
     */
    private fun motoFullPhoto(width: Int, height: Int) = Photo(width, height, separateSession = true, buffers = 2, vivoStill = false,
        binnedGuard = true, holdFocus = true, vendorUsage = true, settleMs = 1200L, onLogicalRequest = true, burstInSession = true, plainPreview = true,
        preview = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888), stillEntries = listOf(
            VendorKeyEntry(MOTO_REMOSAIC, VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
            VendorKeyEntry("com.lenovo.moto.clientapp.is_motcamera2", VendorKeyType.INT, VendorKeyScope.SESSION, "1"),
            VendorKeyEntry("com.lenovo.moto.clientapp.is_motcamera2", VendorKeyType.INT, VendorKeyScope.REQUEST, "1")))

    private const val MOTO_REMOSAIC = "com.lenovo.moto.quadra_cfa.do_remosaic"

    /** Pure: a quarter-filled photo of this kind means another camera app blocked full size until the phone restarts, not a bad lens. */
    fun blockedUntilRestart(photo: Photo?): Boolean = photo?.stillEntries.orEmpty().any { it.name == MOTO_REMOSAIC }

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

    /**
     * 17 Ultra dual-gain modes. The camera lists ISO 12750, but the modes stop at [isoMax] and ignore more (rawr utalpt fork).
     * With RawLens 3.0.0 photos of these lenses timed out (1xD; 4.3D did work) while their viewfinder ran. That fork never sends a
     * still-template request here: its photos are viewfinder frames, or copies of that request. A tester's phone takes the photos
     * with both changes (2026-12-26); which one it needed is not known.
     */
    private fun xiaomi17uDual(lens: Lens, isoMax: Int) = lens.copy(isoMax = isoMax, photoLikeView = true)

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
    /**
     * S24 Ultra 12-bit mode in 16:9 (RawLens Probe 1.38, Android 14, 2026-12-24): every code from 256 to 4095 is used, while
     * the phone still says white 1023. The same mode number in 4:3 stops the camera service.
     */
    private fun galaxy12Bit(name: String, id: String, fps: Int) =
        galaxyMode(name, id, mode = 11, fps = fps, black = 256, white = 4095, sensor = 4080 to 3060)
    /**
     * A 16:9 sensor mode of the S24 Ultra, in photos and, at 60 fps, in video. Same run: 59.7 fps on the main camera (mode 11), 60.0 on
     * 3x (mode 9) and 5x (mode 13). [black] and [white] are the levels of the stored codes, [sensor] the size of the full sensor area.
     * The tele lenses are 0/6 and 0/7 also where 52 and 54 open: those refuse every such mode (probe 1.77, Android 17, 2026-12-25).
     */
    private fun galaxyMode(name: String, id: String, mode: Int, fps: Int, black: Int, white: Int, sensor: Pair<Int, Int>) =
        Lens(name, id, rawSize = "4000x2252", black = black.toDouble(), white = white.toDouble(), rawPreviewFps = fps,
            unlistedSize = true, ownKey = true,
            entries = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map {
                VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, it, "$mode") },
            video = if (fps != 60) null else SensorVideoMode(4000, 2252, rows = 2252, fps = 60, mode = mode, partners = emptySet(),
                black = black, white = white, sensorWidth = sensor.first, sensorHeight = sensor.second, direct = true))
    /** Front camera of the Ultras: S24 Ultra by our probe, the others from the rawr Galaxy fork (v7.5). */
    private val GALAXY_FRONT = Lens("SELF", "1", rawSize = "4000x3000")
    private val GALAXY_MAIN = Lens("1x", "0", rawSize = "4080x3060")
    private val GALAXY_MAIN_50 = Lens("H1x", "0", rawSize = "4080x3060", photo = samsungInSessionPhoto())
    /** Galaxy M35: see [SamsungShot], the only full-size way that is safe on this Exynos phone. */
    private fun samsungShotPhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 1, stillKeys = listOf(SamsungShot.CLIENT),
        vendorUsage = true, cpuUsage = true, binnedGuard = true, samsungShot = true)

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
    private const val NORD_2_CALLER = "com.ss.android.ugc.aweme"
    private const val REALME_14_CALLER = "com.meitu.meiyancamera"

    /** Sensor mode by number in the session and in every request, as the probe sent it. */
    private fun vivoMode(mode: Int) = VendorKeyScope.entries.map { VendorKeyEntry(FORCE_MODE, VendorKeyType.INT, it, "$mode") }

    val all: List<Profile> = listOf(
        Profile(
            id = "vivo_x300_pro",
            name = "vivo X300 Pro",
            description = "Ultra-wide, main, 3.5× telephoto and front at full RAW16 size, H = 50 MP single photos. No root needed.",
            models = setOf("V2514", "V2502A", "V2502DA"),
            lenses = listOf(
                Lens("UW", "4", rawSize = "4080x3060"),
                Lens("1x", "2", rawSize = "4096x3072"),
                Lens("3.5x", "3", rawSize = "4080x3072"),
                Lens("SELF", "1", rawSize = "4080x3060"),
                Lens("HSELF", "1", rawSize = "4080x3060", photo = vivoFrontPhoto()),
                Lens("H1x", "2", rawSize = "4096x3072", photo = vivoRearPhoto(8192)),
                Lens("H3.5x", "3", rawSize = "4080x3072", photo = vivoRearPhoto(8160)),
            ),
        ),
        // RawLens Probe on two V2515 (Android 17, no root), 2026-12-26: all normal lenses and the front 50 MP frame with 2.07 and 2.10; the
        // X300 Pro's rear request gave 11 of 11 full, sharp 50 MP photos on main and tele, up to ISO 6400. 200 MP came out empty. Camera 5
        // is the tele again, for vivo's add-on lens. V2509A is the Chinese model, not seen by us.
        Profile(
            id = "vivo_x300",
            name = "vivo X300",
            description = "Ultra-wide, main, 3× telephoto and front at full RAW16 size, H = 50 MP photos. No root needed. Still being tested.",
            models = setOf("V2515", "V2509A"),
            lenses = listOf(
                Lens("UW", "4", rawSize = "4080x3060"),
                Lens("1x", "2", rawSize = "4080x3072"),
                Lens("3x", "3", rawSize = "4096x3072"),
                Lens("SELF", "1", rawSize = "4080x3060"),
                Lens("HSELF", "1", rawSize = "4080x3060", photo = vivoFrontPhoto()),
                // "RawLens check" 2.11, twice: with vivo's permission and RAW alone this camera's exposure stays at 66 us, ISO 50 and the
                // photo is black; 1x, without the permission, is right. A small preview helped on the X100 Ultra.
                Lens("H1x", "2", rawSize = "4080x3072", companion = RUNNING_PREVIEW, photo = vivoRearPhoto(8160)),
                Lens("H3x", "3", rawSize = "4096x3072", photo = vivoRearPhoto(8192)),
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
                // 2x zoom of the two wide lenses: mode numbers from phone owners, 2026-12-26, colour blocks decided from the live frames.
                Lens("Z28", "4", null, "4096x3072", listOf(FORCE_MODE to 21), quad = true, quadCheck = true),
                Lens("Z70", "3", null, "4080x3064", listOf(FORCE_MODE to 10), quad = true, quadCheck = true),
                Lens("Z170", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 31), 64.0, 1023.0),
                Lens("Z340", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 6), 64.0, 1023.0),
                Lens("H14", "4", null, "4096x3072", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("H35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("H85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0, x300Photo(8192, 6144)),
                Lens("F35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x300Photo(16320, 12256)),
                Lens("F85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0, x300Photo(16320, 12288)),
            ),
        ),
        // RawLens Probe 1.89 on a V2324A (Android 17), 2026-12-26, dim light, stopped early, no DNGs seen yet. The front camera
        // refuses every RAW session. 200 MP crashes the camera service or gives nothing.
        Profile(
            id = "vivo_x100_pro",
            name = "vivo X100 Pro",
            description = "Ultra-wide, main and 4.3× telephoto, H = 50 MP single photos. No root needed. Still being tested.",
            models = setOf("V2324A"),
            lenses = listOf(
                Lens("0.6x", "4", rawSize = "4080x3060"),
                Lens("1x", "2", rawSize = "4096x3072"),
                Lens("4.3x", "3", rawSize = "4096x3072"),
                Lens("H0.6", "4", rawSize = "4080x3060", photo = x100ProQuad(8160, 6120)),
                Lens("H1x", "2", rawSize = "4096x3072", photo = x100ProMain()),
                Lens("H4.3x", "3", rawSize = "4096x3072", photo = x100ProQuad(8192, 6144, camera = 3)),
            ),
        ),
        // Two RawLens Probe runs of one V2366HA (Android 16), 2026-12-24: the same modes switched both times, without vivo's permission.
        // 2x / 7.4x: 2x2 colour blocks, as in-sensor zoom gives (check 1.92: plain Bayer on 2x), measured as 2.0x and 1.9x. Left
        // out: main 13, ultra-wide 2 and 10, tele 4, 6 and 8 (no difference known), tele 7 (4x4 blocks).
        // Run 1.89, 2026-12-26, with vivo's permission: the sensors really run 50 MP, buffers full. The tele
        // has two such modes, 14 (Bayer) and 1 (Quad). D1x: codes 1030 to 16368 in steps of 1, the phone names white 1023. 200 MP crashes
        // the camera service in every way. Main 20 to 28: the same size in coarser steps, or lower.
        // "RawLens check" 1.91, 2026-12-26: colours of all photo lenses right, D1x levels too; tele mode 1 shows the same detail as
        // H3.7 with more grain, so it is no lens. The six others came out white: beside RAW alone the exposure never moves though the phone calls it ready. It works with
        // vivo's permission (photo lenses) or beside a small preview (run 1.89), so a preview keeps running:
        // check 1.92 found all lenses right.
        Profile(
            id = "vivo_x100_ultra",
            name = "vivo X100 Ultra",
            description = "Ultra-wide, main, 3.7× telephoto and front, 2x and 7.4x = in-sensor zoom, H = 50 MP single photos, " +
                "D1x = 14-bit single photos, 4096x2632. No root needed.",
            models = setOf("V2366HA", "V2366GA"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "4096x3072", companion = RUNNING_PREVIEW),
                Lens("1x", "0", rawSize = "4096x3072", companion = RUNNING_PREVIEW),
                Lens("2x", "0", rawSize = "4096x3072", companion = RUNNING_PREVIEW, quad = true, quadCheck = true, entries = vivoMode(12)),
                Lens("3.7x", "4", rawSize = "4080x3072", companion = RUNNING_PREVIEW),
                Lens("7.4x", "4", rawSize = "4080x3072", companion = RUNNING_PREVIEW, quad = true, quadCheck = true, entries = vivoMode(5)),
                Lens("SELF", "1", rawSize = "4080x3072", companion = RUNNING_PREVIEW),
                Lens("H0.6", "3", rawSize = "4096x3072", photo = x100Photo(8192, 6144, 0)),
                Lens("H1x", "0", rawSize = "4096x3072", photo = x100Photo(8192, 6144, 0)),
                Lens("H3.7", "4", rawSize = "4080x3072", photo = x100Photo(8160, 6144, 14)),
                Lens("HSELF", "1", rawSize = "4080x3072", photo = x100Photo(8160, 6144, 0, block = 2)),
                Lens("D1x", "0", rawSize = "4096x3072", photo = x100Photo(4096, 2632, 19, levels = 1023 to 16368)),
            ),
        ),
        // RawLens Probe 1.76 on an SH-51D (Android 16), 2026-12-25: a full 7936x5952 Bayer frame in sensor mode 0 by Android's own way,
        // only after a running preview. Front without RAW, no other mode answers. Beside RAW alone the phone's exposure stays at 269 us,
        // ISO 50 in any light (checks 1.77 and 1.89), so a small preview keeps running.
        Profile(
            id = "sharp_aquos_r8_pro",
            name = "Sharp AQUOS R8 pro",
            description = "Main camera, and H1x = 47 MP single photos. No root needed. Still being tested.",
            models = setOf("SH-51D"),
            lenses = listOf(
                Lens("1x", "0", rawSize = "3968x2976", companion = RUNNING_PREVIEW),
                Lens("H1x", "0", rawSize = "3968x2976", companion = RUNNING_PREVIEW, photo = Photo(7936, 5952, separateSession = true, buffers = 2, vivoStill = false,
                    binnedGuard = true, cpuUsage = true, settleMs = 1200L, maxResolution = true,
                    preview = PrivateStream(640, 480, 0L, android.graphics.ImageFormat.YUV_420_888))),
            ),
        ),
        // RawLens Probe 1.26, 2026-12-24. The front camera has no RAW. 50 and 200 MP gave no picture.
        Profile(
            id = "vivo_x200_pro",
            name = "vivo X200 Pro",
            description = "Ultra-wide, main and 3.7× telephoto. The 72 empty rows of the main camera are cut off photos. No root needed.",
            models = setOf("V2413", "V2413A"),
            lenses = listOf(
                Lens("UW", "4", rawSize = "4080x3060"),
                Lens("1x", "2", rawSize = "4096x3072", rows = 3000),
                Lens("3.7x", "3", rawSize = "4080x3072"),
            ),
        ),
        // RawLens Probe 1.38, 2026-12-24. The ultra-wide shows itself only to some apps; the mono camera opens in no way.
        Profile(
            id = "oneplus_nord_2",
            name = "OnePlus Nord 2",
            description = "Ultra-wide, main and front. The phone shows the ultra-wide only to some apps, so \"Open camera as\" is set to " +
                "$NORD_2_CALLER when it is off. No root needed.",
            models = setOf("DN2103", "DN2101"),
            callerPackage = NORD_2_CALLER,
            lenses = listOf(
                Lens("0.6x", "2", rawSize = "3264x2448"),
                Lens("1x", "0", rawSize = "4096x3072"),
                Lens("SELF", "1", rawSize = "3264x2448"),
            ),
        ),
        // RawLens Probe 1.63 on an RMX5051 (Android 15), 2026-12-25. The ultra-wide and tele show themselves only to some apps. 48mm
        // and 146mm: DNGs of probe 1.83 show exactly the centre half of the 50 MP picture, with its detail. Left out: mode 7 (named
        // 60 fps, ran at 30), main 11, tele 9 and 10, front 4 (the normal picture), main mode 10 (the same zoom at 24 fps).
        Profile(
            id = "realme_14_pro_plus",
            name = "realme 14 Pro+",
            description = "16 / 24 / 73 mm and front, 48 and 146 mm = 2x in-sensor zoom, H = 50 MP and HSELF = 32 MP single photos. The phone shows the " +
                "ultra-wide and tele only to some apps, so \"Open camera as\" is set to $REALME_14_CALLER when it is off. No root needed. Still being tested.",
            models = setOf("RMX5051"),
            callerPackage = REALME_14_CALLER,
            lenses = listOf(
                Lens("16mm", "2", rawSize = "3264x2448"),
                Lens("24mm", "0", rawSize = "4096x3072"),
                Lens("48mm", "0", rawSize = "4096x3072", entries = dodgeMode(2)),
                Lens("73mm", "3", rawSize = "4096x3072"),
                Lens("146mm", "3", rawSize = "4096x3072", entries = dodgeMode(2)),
                Lens("SELF", "1", rawSize = "3264x2448"),
                Lens("H24", "0", rawSize = "4096x3072", photo = dodgePhoto(8192, 6144)),
                Lens("H73", "3", rawSize = "4096x3072", photo = dodgePhoto(8192, 6144)),
                Lens("HSELF", "1", rawSize = "3264x2448", photo = dodgePhoto(6528, 4896)),
            ),
        ),
        // RawLens Probe 1.53 and 1.60 on a BKQ-AN10 (Android 17), 2026-12-25. Left out: 50 and 200 MP (only a 12 MP picture in the
        // big buffer), 60 fps (refused), 14-bit (no sign of it), and camera 9, the same tele with another colour order.
        // "RawLens check" 1.63, 2026-12-26: all 7 lenses give photos and bursts; the DNGs show right colours, camera 5's too.
        Profile(
            id = "honor_magic8_pro",
            name = "Honor Magic8 Pro",
            description = "13 / 23 / 85 mm and front, 46 and 170 mm = 2x, 340 mm = 4x in-sensor zoom. No root needed. Still being tested.",
            models = setOf("BKQ-AN10", "BKQ-AN90", "BKQ-N49"),
            lenses = listOf(
                Lens("13mm", "4", rawSize = "4032x3024"),
                Lens("23mm", "2", rawSize = "4096x3072"),
                // The phone says black 256 in this mode, but the darkest codes lie at 60 to 64, up to 997 in bright light.
                Lens("46mm", "2", rawSize = "4096x3072", black = 64.0, white = 1023.0, quad = true, entries = HONOR_ZOOM_2X),
                Lens("85mm", "5", rawSize = "4080x3072"),
                Lens("170mm", "5", rawSize = "4080x3072", quad = true, entries = HONOR_ZOOM_2X),
                Lens("340mm", "5", rawSize = "4080x3072", entries = motoMode(5)),
                Lens("SELF", "1", rawSize = "4096x3072"),
            ),
        ),
        // RawLens Probe 1.43 on a CPH2653 (Android 16), 2026-12-25. "RawLens check" 1.82 in good light: all 14 lenses give photos and
        // bursts, and the pictures show the colour layouts named here (H3x Quad, the others Bayer).
        Profile(
            id = "oneplus_13",
            name = "OnePlus 13",
            description = "Ultra-wide, main, 3x and front, 2x / 6x = in-sensor zoom, 0.6D = 12-bit ultra-wide, 60 = 60 fps in 4:3 (UW60 = ultra-wide), " +
                "H = 50 MP and HSELF = 32 MP single photos. No root needed. Still being tested.",
            models = setOf("CPH2653", "CPH2655", "CPH2649", "PJZ110"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "4096x3072"),
                Lens("1x", "0", rawSize = "4096x3072"),
                Lens("3x", "4", rawSize = "4096x3072"),
                Lens("SELF", "1", rawSize = "3280x2464"),
                // Zoom modes the driver marks HWR: the sensor remosaics them itself, so the frames are Bayer.
                Lens("2x", "0", rawSize = "4096x3072", entries = dodgeMode(19)),
                Lens("6x", "4", rawSize = "4096x3072", entries = dodgeMode(17)),
                // The driver calls mode 3 DCG; its darkest codes lie around 256, four times the normal black.
                Lens("0.6D", "3", rawSize = "4096x3072", black = 256.0, white = 4095.0, entries = dodgeMode(3)),
                qualcomm60("UW60", "3", 5, "4096x3072"),
                qualcomm60("1x60", "0", 2, "4096x3072"),
                qualcomm60("3x60", "4", 13, "4096x3072"),
                Lens("H0.6", "3", rawSize = "4096x3072", photo = dodgePhoto(8192, 6144, mode = 0)),
                Lens("H1x", "0", rawSize = "4096x3072", photo = dodgePhoto(8192, 6144)),
                Lens("H3x", "4", rawSize = "4096x3072", photo = dodgePhoto(8192, 6144, mode = 16, block = 2, order = 2)),
                Lens("HSELF", "1", rawSize = "3280x2464", photo = dodgePhoto(6560, 4928)),
            ),
        ),
        Profile(
            id = "vivo_x200_ultra",
            name = "vivo X200 Ultra",
            description = "Standard lenses, Z = 2x in-sensor zoom (RAW10, Quad remosaiced by RawLens), H = 50 MP and F = 200 MP sensor mode " +
                "saved at 50 MP, single photos. HSELF = 50 MP front photos.",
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
                // Probe 2026-12-24: 30 fps without vivo's permission, 2x2 colour blocks. The doubling was measured for 28 and 70 only.
                Lens("Z28", "4", "RAW10", "4096x3072", listOf(FORCE_MODE to 21), 64.0, 1023.0, quad = true),
                Lens("Z70", "3", "RAW10", "4096x3072", listOf(FORCE_MODE to 7), 64.0, 1023.0, quad = true),
                Lens("Z170", "5", "RAW10", "4080x3072", listOf(FORCE_MODE to 5), 64.0, 1023.0, quad = true),
                Lens("SELF", "1"),
                Lens("HSELF", "1", rawSize = "4080x3072", photo = x200Photo(8160, 6144, 0, block = 2)),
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
            description = "0.6x, 1x and front, 2x = in-sensor zoom, H1x = 50 MP (8192x6144) photos " +
                "beside the live viewfinder (single, or merged LK-R v2/MFSR v2 bursts when a merge engine is on), " +
                "60fps = 4096x2304 at 60 fps (sensor mode 9). HDR+ takes single photos on H1x. " +
                "0.6x, 2x and SELF are new and still being tested.",
            models = setOf("25053PCD1G", "25053PCD1I", "25053PC47G", "25053PC47I"),
            devices = setOf("onyx"),
            probeNativeQuad = true,
            lenses = listOf(
                Lens("1x", "0", rawSize = "4096x3072"),
                Lens("H1x", "0", rawSize = "4096x3072", photo = pocoPhoto()),
                Lens("60fps", "0", rawSize = "4096x2304", rawPreviewFps = 60),
                // RawLens Probe 1.26 on a 25053PC47I, 2026-12-24. Mode 4 = 2x crop as Bayer (3 is the same crop as Quad).
                Lens("2x", "0", rawSize = "4096x3072", entries = auroraMode(4)),
                Lens("0.6x", "2", rawSize = "3264x2448"),
                Lens("SELF", "1", rawSize = "2592x1944"),
            ),
        ),
        Profile(
            id = "samsung_s26_ultra",
            name = "Galaxy S26 Ultra",
            description = "Ultra-wide, main, 3x and 5x lenses, H = 50 MP single photos on the ultra-wide, " +
                "main and 5x, UW60 = ultra-wide at 60 fps in 4:3.",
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
                // RawLens Probe 1.53 on an SM-S9480 (Android 17), 2026-12-25: 60.1 fps, camera 2 opened directly.
                qualcomm60("UW60", "2", 0, "4080x3060"),
                GALAXY_FRONT,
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
                GALAXY_WIDE_50, GALAXY_MAIN_50, GALAXY_5X_50, GALAXY_FRONT,
            ),
        ),
        Profile(
            id = "samsung_s24_ultra",
            name = "Galaxy S24 Ultra",
            description = "Ultra-wide, main, 3x and 5x lenses, H = 50 MP photos on the main and 5x, " +
                "L1x = main camera in a continuous 50 MP session, 1xD and 5xD = 12-bit photos in 16:9, 1xD, 3x60 and 5x60 = 60 fps in 16:9, also in video (found on Android 14).",
            models = galaxy("S928"), devices = setOf("e3q"),
            lenses = listOf(
                galaxyWide("4000x3000"), GALAXY_MAIN,
                galaxyTele("3x", "52", "0/6", "4000x3000"),
                galaxyTele("5x", "54", "0/7", "4080x3060"),
                GALAXY_MAIN_50,
                Lens("L1x", "0/5", photo = samsungLivePhoto(), ownKey = true),
                GALAXY_5X_50,
                galaxy12Bit("1xD", "0", 60),
                galaxy12Bit("5xD", "0/7", 0),
                galaxyMode("3x60", "0/6", mode = 9, fps = 60, black = 64, white = 1023, sensor = 4000 to 3000),
                galaxyMode("5x60", "0/7", mode = 13, fps = 60, black = 256, white = 4095, sensor = 4080 to 3060),
                GALAXY_FRONT,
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
                GALAXY_MAIN_50, GALAXY_FRONT,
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
                GALAXY_FRONT,
            ),
        ),
        // RawLens Probe on an SM-S921B (Android 17, no root), 2026-12-24: these five deliver RAW, 5 and 6 open only through 0,
        // and nothing larger is safe (SamsungRawCompatibility.exynos). The Snapdragon S24 stays in the shared profile below.
        Profile(
            id = "samsung_s24_exynos",
            name = "Galaxy S24 (Exynos)",
            description = "Ultra-wide, main and 3x lenses, SELF = whole front camera, SELF2 = its closer view. No 50 MP photos: " +
                "they can restart this phone.",
            models = setOf("SM-S921B", "SM-S921N", "SM-S921E"), devices = setOf("e1s"),
            lenses = listOf(
                Lens("0.6x", "2", rawSize = "4000x3000"), GALAXY_MAIN,
                Lens("3x", "0/6", rawSize = "3648x2736"),
                Lens("SELF", "1", rawSize = "4000x3000"),
                Lens("SELF2", "3", rawSize = "3392x2544"),
            ),
        ),
        // RawLens Probe on an SM-M356B (Android 17, no root), 2026-12-26: 10 of 10 photos of 50 MP, under a Samsung name and without one.
        Profile(
            id = "samsung_m35",
            name = "Galaxy M35",
            description = "Ultra-wide and main lenses, and H1x = 50 MP photos on the main camera. H1x takes about 2 seconds per photo, " +
                "always with the phone's own exposure, and does not merge.",
            models = setOf("SM-M356B", "SM-M356E"), devices = setOf("m35x"),
            lenses = listOf(
                Lens("0.6x", "2", rawSize = "3264x2448"), GALAXY_MAIN,
                Lens("H1x", SamsungShot.CAMERA, rawSize = "4080x3060", photo = samsungShotPhoto()),
            ),
        ),
        Profile(
            id = "samsung_s_fold_50mp",
            name = "Galaxy S / Z Fold4-6",
            description = "Ultra-wide, main and 3x lenses, and H1x = 50 MP photos on the main camera.",
            models = galaxy("S901", "S906", "S911", "S916", "S921", "S926", "S931", "S936", "S942", "S947",
                "F936", "F946", "F956") - setOf("SM-S921B", "SM-S921N", "SM-S921E"),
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
        // RawLens check 1.77 on a 25128PNA1C (Android 17, HyperOS 4), 2026-12-25: 15 of 16 work. 0.6D is 12-bit (codes to 4095) while the
        // phone names white 1023. F4.3's session is refused there and takes the camera service down.
        Profile(
            id = "xiaomi_17_ultra",
            name = "Xiaomi 17 Ultra",
            description = "Standard lenses, D = DCG/DSG 14-bit sensor modes, H = 50 MP photos (Q = native Quad, " +
                "remosaiced by RawLens), IZ = in-sensor zoom, F4.3 = 200 MP tele saved at 50 MP.",
            models = setOf("25128PNA1G", "25128PNA1C", "2512BPNDAG", "2512BPNDAC", "2512BPNDAI"),
            devices = setOf("nezha"),
            lenses = listOf(
                Lens("0.6x", "3"),
                xiaomi17uDual(Lens("0.6D", "3", black = 256.0, white = 4095.0, entries = listOf(xiaomiMode(3))), 500),
                Lens("H0.6", "3", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = true)),
                Lens("1x", "2"),
                xiaomi17uDual(Lens("1xD", "2", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(4))), 797),
                Lens("H1x", "2", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = true)),
                Lens("H1xQ", "2", rawSize = "4096x3072",
                    photo = xiaomiPhoto(8192, 6144, 11, remosaic = true, block = 2)),
                Lens("1xIZ", "2", rawSize = "4096x3072", quad = true, entries = listOf(xiaomiMode(2))),
                Lens("4.3x", "4", entries = XIAOMI_17U_TELE),
                xiaomi17uDual(Lens("4.3D", "4", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(6)) + XIAOMI_17U_TELE), 320),
                Lens("H4.3", "4", rawSize = "4080x3072", entries = XIAOMI_17U_TELE,
                    photo = xiaomiPhoto(8160, 6144, 1, remosaic = false)),
                Lens("H4.3Q", "4", rawSize = "4080x3072", entries = XIAOMI_17U_TELE,
                    photo = xiaomiPhoto(8160, 6144, 2, remosaic = false, block = 2)),
                Lens("F4.3", "4", "RAW10", "4080x3072", black = 64.0, white = 1023.0, operatingMode = 36868,
                    companion = XIAOMI_17U_200_COMPANION,
                    entries = XIAOMI_17U_TELE + VendorKeyEntry(XIAOMI_REMOSAIC, VendorKeyType.BYTE, VendorKeyScope.REQUEST, "0"),
                    photo = xiaomiPhoto(16320, 12288, null, remosaic = true, block = 4,
                        format = android.graphics.ImageFormat.RAW10), maxSdk = 36),
                Lens("4.3IZ", "4", quad = true, entries = listOf(xiaomiMode(9)) + XIAOMI_17U_TELE),
                Lens("SELF", "1", "RAW10"),
                xiaomi17uDual(Lens("SELFD", "1", rawSize = "4096x2304", black = 1024.0, white = 16383.0, entries = listOf(xiaomiMode(3))), 797),
            ),
        ),
        // Modes from the RawLens Probe run and sensor files of 2026-12-23. The main sensor (LYT-900) obeys current_mode
        // only through logical camera 0; opened as camera 2 it stays in its normal mode.
        // RUNNING_PREVIEW: opened directly, cameras 1 to 5 mostly run no exposure, focus or white balance beside RAW alone. 3.2x, 5x and 10x
        // came out blurred and without a white balance (HyperOS 4, 2026-12-26). Focus and white balance did run beside a preview (2026-12-24).
        Profile(
            id = "xiaomi_14_ultra",
            name = "Xiaomi 14 Ultra",
            description = "Standard lenses, H = 50 MP photos, 1xD = finer 14-bit RAW, 1xD+ = finest 14-bit RAW in 16:9, " +
                "2x = in-sensor zoom. The extra lenses are new and still being tested.",
            models = setOf("24030PN60G", "24031PN0DC"),
            devices = setOf("aurora"),
            lenses = listOf(
                Lens("0.5x", "3", companion = RUNNING_PREVIEW),
                Lens("1x", "0"),
                Lens("3.2x", "4", companion = RUNNING_PREVIEW),
                Lens("5x", "5", companion = RUNNING_PREVIEW),
                Lens("SELF", "1", companion = RUNNING_PREVIEW),
                // No f2.8 / f4 lens: with those settings the photo kept the brightness and the blur of 1x (check on HyperOS 4, 2026-12-26).
                Lens("1xD", "0", rawSize = "4096x3072", entries = auroraMode(7)),
                Lens("1xD+", "0", rawSize = "4096x2304", entries = auroraMode(23)),
                Lens("2x", "0", rawSize = "4096x3072", quad = true, quadCheck = true, entries = auroraMode(6)),
                // No 10x: the tele has a 2x zoom mode (3), but it stayed in mode 1 with every request, the picture was the 5x one (2026-12-26).
                // lead = 10: after four frames the tele lenses were still on their way to the asked distance and the photos were soft.
                Lens("H0.5", "3", rawSize = "4096x3072", companion = RUNNING_PREVIEW, photo = auroraPhoto(12, lead = 10)),
                Lens("H1x", "2", rawSize = "4096x3072", companion = RUNNING_PREVIEW, photo = auroraPhoto(22, lead = 10)),
                Lens("H3.2", "4", rawSize = "4096x3072", companion = RUNNING_PREVIEW, photo = auroraPhoto(12, lead = 10)),
                Lens("H5x", "5", rawSize = "4096x3072", companion = RUNNING_PREVIEW, photo = auroraPhoto(15, lead = 10)),
                Lens("H0.5B", "3", rawSize = "4096x3072", photo = auroraOldPhoto(), maxSdk = 36),
                Lens("H1xB", "2", rawSize = "4096x3072", photo = auroraOldPhoto(), maxSdk = 36),
                Lens("H3.2B", "4", rawSize = "4096x3072", photo = auroraOldPhoto(), maxSdk = 36),
                Lens("H5xB", "5", rawSize = "4096x3072", photo = auroraOldPhoto(), maxSdk = 36),
            ),
        ),
        // RawLens Probe on HyperOS 3 (Android 16, no root), 2026-12-24: full 8192x6144 frames on all four rear lenses, running at
        // 30 / 15 / 12 / 15 fps, black at the 64 the phone names. The scene was nearly dark, so the other sensor modes (3, 4, 10,
        // 11, 14-17 on camera 0) and the front's 32 MP pixel order are unknown and left out. H1x slowed to 15 fps: 100 MB a frame.
        Profile(
            id = "xiaomi_13_ultra",
            name = "Xiaomi 13 Ultra",
            description = "Standard lenses, H = 50 MP photos on all four rear cameras, f4 = main lens at f/4. The H lenses and f4 are new and still being tested.",
            models = setOf("2304FPN6DG", "2304FPN6DC"),
            devices = setOf("ishtar"),
            lenses = listOf(
                Lens("0.5x", "3"),
                Lens("1x", "0"),
                Lens("3.2x", "4"),
                Lens("5x", "5"),
                Lens("SELF", "1"),
                Lens("f4", "0", entries = ReportedSettings.aperture("4.0")),
                Lens("H0.5", "3", rawSize = "4096x3072", photo = auroraPhoto(15, levels = null)),
                Lens("H1x", "2", rawSize = "4096x3072", photo = auroraPhoto(15, levels = null)),
                Lens("H3.2", "4", rawSize = "4096x3072", photo = auroraPhoto(12, levels = null)),
                Lens("H5x", "5", rawSize = "4096x3072", photo = auroraPhoto(15, levels = null)),
            ),
        ),
        // Two full RawLens Probe runs of one phone (HyperOS 3, no root), 2026-12-24. Modes 5 and 20 give 14-bit codes in steps of 1
        // (the normal mode: steps of 16); which of them has cleaner shadows is unknown, so both are here. Mode 19 = 2x crop, Bayer.
        // 50 MP: 3, 4 and the front run in the session of the 14 Ultra (only 3.4 fps on 3 and 4). On camera 2 the camera service
        // stopped right after it, so the main lens takes the Xiaomi 17 Ultra photo. All full sizes are 64 / 1023, the main's
        // normal mode is 1024 / 16383.
        Profile(
            id = "xiaomi_14",
            name = "Xiaomi 14",
            description = "Standard lenses and front, H = 50 MP photos, H32 = 32 MP front photos, 1xD and 1xD2 = two finer 14-bit " +
                "RAW modes, 2x = in-sensor zoom. The extra lenses are new and still being tested.",
            models = setOf("23127PN0CG", "23127PN0CC"),
            devices = setOf("houji"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "4080x3072"),
                Lens("1x", "0", rawSize = "4096x3072"),
                Lens("3.2x", "4", rawSize = "4080x3072"),
                Lens("SELF", "1", rawSize = "3264x2448"),
                Lens("1xD", "0", rawSize = "4096x3072", entries = auroraMode(20)),
                Lens("1xD2", "0", rawSize = "4096x3072", entries = auroraMode(5)),
                Lens("2x", "0", rawSize = "4096x3072", entries = auroraMode(19)),
                Lens("H0.6", "3", rawSize = "4080x3072", photo = auroraPhoto(10, levels = null).copy(width = 8160)),
                Lens("H1x", "2", rawSize = "4096x3072", photo = pocoPhoto().let { it.copy(settleMs = 1200L, holdFocus = true,
                    vendorUsage = true, levels = 64 to 1023, stillEntries = it.stillEntries + XIAOMI_CLIENT) }),
                Lens("H3.2", "4", rawSize = "4080x3072", photo = auroraPhoto(10, levels = null).copy(width = 8160)),
                Lens("H32", "1", rawSize = "3264x2448", photo = auroraPhoto(12, levels = null).copy(width = 6528, height = 4896)),
            ),
        ),
        // RawLens Probe, 2026-12-24 (MIUI 14, Android 12, no root): 2 and 3 are hidden but open directly. The 64 MP size is never
        // given as RAW, 4 is the 2 MP depth camera, 5 to 11 repeat the others and give no RAW. Not for the plain K30 Pro (lmi).
        Profile(
            id = "redmi_k30_pro_zoom",
            name = "Redmi K30 Pro Zoom",
            description = "Ultra-wide, main, 3x tele and front. No 64 MP RAW: the phone does not offer it.",
            models = setOf("Redmi K30 Pro Zoom Edition"),
            devices = setOf("lmipro"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "4208x3120"),
                Lens("1x", "0", rawSize = "4624x3472"),
                Lens("3x", "2", rawSize = "3264x2448"),
                Lens("SELF", "1", rawSize = "2592x1940"),
            ),
        ),
        // RawLens Probe 1.38, 2026-12-24 (HyperOS 3, Android 16, MediaTek, no root): 2, 3 and 4 are hidden but open directly,
        // 10-bit. 2 and 4 list 8192x6144, every session with it was refused; HDR and in-sensor zoom requests changed nothing.
        Profile(
            id = "xiaomi_17t",
            name = "Xiaomi 17T",
            description = "Ultra-wide, main, 5x tele and front, all at normal size. No 50 MP: the phone refused it.",
            models = setOf("2602DPT53G"),
            devices = setOf("chagall"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "4000x3000"),
                Lens("1x", "2", rawSize = "4096x3072"),
                Lens("5x", "4", rawSize = "4096x3072"),
                Lens("SELF", "1", rawSize = "3280x2464"),
            ),
        ),
        // RawLens Probe, two runs of 2026-12-24 (Android 13, no root): 2 and 3 are hidden but open directly. Every 50 MP try filled a
        // quarter or gave no frame. The ultra-wide names a sensor half its real size, so its 26 mm is about 13.
        Profile(
            id = "nubia_nx713j",
            name = "nubia NX713J",
            description = "UW = ultra-wide, 35 mm main, 80 mm tele and front, all at normal size.",
            models = setOf("NX713J"),
            devices = setOf("pq82a02"),
            lenses = listOf(
                Lens("UW", "2", rawSize = "4000x3000"),
                Lens("35mm", "0", rawSize = "4096x3072"),
                Lens("80mm", "3", rawSize = "3264x2448"),
                Lens("SELF", "1", rawSize = "2304x1728"),
            ),
        ),
        // RawLens Probe 2.08, 2026-12-26 (Android 15, no root, little light): 2 and 3 are hidden but open directly. The phone lists 50 and
        // 64 MP, but every try filled a quarter or gave no photo. No sensor-mode switch changed the picture.
        Profile(
            id = "nubia_z60_ultra",
            name = "nubia Z60 Ultra",
            description = "18 mm ultra-wide, 35 mm main, 85 mm tele and front, all at normal size.",
            models = setOf("NX721J"),
            devices = setOf("pq83a01"),
            lenses = listOf(
                Lens("18mm", "2", rawSize = "4096x3072"),
                Lens("35mm", "0", rawSize = "4096x3072"),
                Lens("85mm", "3", rawSize = "4624x3472", fallbackId = "4/3"),
                Lens("SELF", "1", rawSize = "1920x1080"),
            ),
        ),
        // rawr utalpt fork 13f4868 xiaomi_15_ultra v1. Left out: live 50 MP viewfinder lenses (highResLive), the
        // 50>25 "half" output, phase fit.
        // H14, H69 and H32 from a RawLens Probe 1.33 run (HyperOS 3, Android 16, 2026-12-24): full buffers, plain Bayer, 64 / 1023.
        Profile(
            id = "xiaomi_15_ultra",
            name = "Xiaomi 15 Ultra",
            description = "14 / 23 / 69 / 95 mm, H = 50 MP photos, H32 = 32 MP front photos, F95 = 50 MP tele photos (Q = native Quad), " +
                "D23 = 14-bit DCG photos with cleaner shadows, " +
                "D95 = DCG HDR tele, IZ = 46 / 200 / 380 mm in-sensor zoom.",
            models = setOf("25010PN30G", "25010PN30I", "25010PN30C"),
            devices = setOf("xuanyuan"),
            lenses = listOf(
                Lens("14mm", "3", "RAW10", "4096x3072"),
                Lens("23mm", "2", "RAW10", "4096x3072"),
                Lens("H23", "2", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = false)),
                Lens("D23", "2", rawSize = "4096x3072", photo = xuanyuanDcgPhoto()),
                Lens("H14", "3", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = false, useCase = false)),
                Lens("46IZ", "2", "RAW10", "4096x3072", entries = listOf(xiaomiMode(3))),
                Lens("H69", "4", rawSize = "4096x3072", photo = xiaomiPhoto(8192, 6144, 0, remosaic = false, useCase = false)),
                Lens("H32", "1", rawSize = "3264x2448", photo = xiaomiPhoto(6528, 4896, 0, remosaic = true)),
                Lens("69mm", "4", "RAW10", "4096x3072"),
                Lens("95mm", "5", "RAW10", "4080x3072"),
                Lens("F95", "5", "RAW10", "4080x3072", operatingMode = 36868, companion = XIAOMI_17U_200_COMPANION,
                    photo = xuanyuanTelePhoto(quad = false)),
                Lens("F95Q", "5", "RAW10", "4080x3072", operatingMode = 36868, companion = XIAOMI_17U_200_COMPANION,
                    photo = xuanyuanTelePhoto(quad = true)),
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
            description = "14 / 23 / 59 mm and front, H = 50 MP photos (H14 native Quad), H32 = 32 MP front photos, D23 = 14-bit " +
                "DCG photos (10 MP), 118IZ = 2x in-sensor zoom of the tele. D23 and 118IZ are new and still being tested.",
            models = setOf("24129PN74G", "24129PN74I", "24129PN74C"),
            devices = setOf("dada"),
            lenses = listOf(
                Lens("14mm", "3", "RAW10", "4080x3072", companion = DADA_PREVIEW),
                Lens("H14", "3", rawSize = "4080x3072", photo = dadaWidePhoto(), companion = DADA_PREVIEW),
                Lens("23mm", "2", "RAW10", "4096x3072", companion = DADA_PREVIEW),
                Lens("H23", "2", rawSize = "4096x3072", photo = dadaPhoto(8192, 6144), companion = DADA_PREVIEW),
                Lens("59mm", "0/4", "RAW10", "4096x3072"),
                Lens("H59", "4", rawSize = "4096x3072", photo = dadaPhoto(8192, 6144), companion = DADA_PREVIEW),
                Lens("SELF", "1", "RAW10", "3264x2448"),
                Lens("H32", "1", rawSize = "3264x2448", photo = dadaPhoto(6528, 4896, idle = true)),
                Lens("D23", "0", rawSize = "4096x3072", photo = dadaDcgPhoto()),
                Lens("118IZ", "0/4", rawSize = "4096x3072", entries = auroraMode(2)),
            ),
        ),
        // RawLens Probe 1.26 - 1.33 runs of one phone, 2026-12-24. 48 MP shows no more detail than 36 MP, only the rows above
        // and below. Left out: the 14-bit mode in 16:9 (5), the same data as mode 4 with less picture.
        Profile(
            id = "motorola_signature",
            name = "Motorola Signature",
            description = "13 / 23 / 70 mm and front, D1x = 14-bit DCG photos with cleaner shadows, H1x = 36 MP photos in 16:9, " +
                "V1x = 14-bit DCG video in 16:9 at 60 fps, VF1x = the same of the full sensor, 4:3 at 30 fps, " +
                "2x = in-sensor zoom, 48MP and H3x = full-size photos of the main and tele lens. No root needed. " +
                "The extra lenses are new and still being tested.",
            models = setOf("motorola signature"),
            devices = setOf("vantage"),
            lenses = listOf(
                Lens("0.6x", "3", rawSize = "3840x2880"),
                Lens("1x", "2", rawSize = "4000x3000"),
                Lens("3x", "5", rawSize = "4096x3072"),
                Lens("D1x", "2", rawSize = "4000x3000", photo = motoDcgPhoto()),
                Lens("H1x", "2", rawSize = "4000x3000", photo = motoWidePhoto()),
                Lens("V1x", "2", rawSize = "4000x3000", video = MOTO_DCG_VIDEO),
                Lens("VF1x", "2", rawSize = "4000x3000", video = MOTO_DCG_FULL_VIDEO),
                Lens("48MP", "2", rawSize = "4000x3000", photo = motoFullPhoto(8000, 6000)),
                Lens("H3x", "5", rawSize = "4096x3072", photo = motoFullPhoto(8192, 6144)),
                Lens("2x", "2", rawSize = "4000x3000", quad = true, quadCheck = true, entries = motoMode(2)),
                // No 6x: the tele only zooms after the switch that breaks 48MP and H3x, see motoFullPhoto. H3x has the same pixels.
                Lens("SELF", "1", rawSize = "4096x3072"),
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
        // A ZIP from a Snapdragon Galaxy must not restart an Exynos one either.
        val photo = recipe.photo?.takeUnless { if (it.samsungShot) !SamsungShot.proven(cameraId) else SamsungRawCompatibility.exynos }
        return Lens(key.removePrefix(VirtualLens.READOUT_PREFIX), cameraId ?: return null, photo = photo, quad = recipe.quad,
            quadCheck = recipe.quadCheck, companion = recipe.companion, distortion = recipe.distortion, rows = recipe.rows)
    }

    /** The lens of this phone's own profiles behind [key]. */
    fun ownLens(cameraId: String?, key: String?): Lens? = known(cameraId, key, Build.MODEL)

    private fun known(cameraId: String?, key: String?, model: String): Lens? =
        matching(model).flatMap(::plans).firstOrNull { (lens, k) -> lens.cameraId == cameraId && k == key }?.first

    /** The recorders' own sensor mode of this lens, unless the phone refused it since the app started. */
    fun videoMode(cameraId: String?, key: String?, model: String = Build.MODEL): SensorVideoMode? =
        known(cameraId, key, model)?.video?.takeIf { it !in SensorVideoMode.refused }

    /** Rows of a photo of this lens that hold a picture, 0 = all ([Lens.rows]). */
    fun validRows(cameraId: String?, key: String?, model: String = Build.MODEL): Int =
        (known(cameraId, key, model) ?: stored(cameraId, key))?.rows ?: 0

    /** Highest ISO of this lens's sensor mode, null = what the phone lists ([Lens.isoMax]). */
    fun isoMax(cameraId: String?, key: String?, model: String = Build.MODEL): Int? =
        known(cameraId, key, model)?.isoMax?.takeIf { it > 0 }

    /** Photos of this lens use the viewfinder's kind of request ([Lens.photoLikeView]). */
    fun photoLikeView(cameraId: String?, key: String?, model: String = Build.MODEL): Boolean =
        known(cameraId, key, model)?.photoLikeView == true

    /**
     * This lens runs in a sensor mode whose size the phone does not list. The video screen opens the camera's normal size, so the
     * mode and its levels must stay out of it; only a take itself may use the mode ([Lens.video]).
     */
    fun unlistedSize(cameraId: String?, key: String?, model: String = Build.MODEL): Boolean =
        known(cameraId, key, model)?.unlistedSize == true

    /** What a lens profile ZIP must carry for the lens behind [key], when this phone's own profiles know it. */
    fun recipe(cameraId: String, key: String, model: String = Build.MODEL, device: String? = Build.DEVICE): LensRecipe? {
        val profiles = matching(model, device)
        val lens = profiles.flatMap(::plans).firstOrNull { (lens, k) -> k == key && lens.cameraId == cameraId }?.first
            ?: profiles.firstNotNullOfOrNull { p ->
                nativeQuadLens(p)?.takeIf { it.cameraId == cameraId && VirtualLens.settingsKeyOf(virtualId(p, it)) == key } }
            ?: return null
        return LensRecipe(lens.photo, lens.quad, lens.quadCheck, lens.companion, lens.distortion, rows = lens.rows).takeIf { it.needed }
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

    /**
     * Profiles made for this phone model, or for its device codename when given. On an [exynos] Galaxy without the 50 MP
     * lenses, whose size restarts the phone; one added earlier then opens as an ordinary 12 MP lens.
     */
    fun matching(model: String = Build.MODEL, device: String? = Build.DEVICE,
        exynos: Boolean = SamsungRawCompatibility.exynos, sdk: Int = Build.VERSION.SDK_INT): List<Profile> =
        all.filter { model.trim() in it.models || device?.trim()?.lowercase() in it.devices }
            .map { p -> if (p.lenses.all { sdk <= it.maxSdk }) p else p.copy(lenses = p.lenses.filter { sdk <= it.maxSdk }) }
            .map { profile ->
            val safe = profile.lenses.filter { it.photo == null || it.photo.samsungShot }
            if (!exynos || !profile.id.startsWith("samsung_") || safe.size == profile.lenses.size) profile
            else profile.copy(lenses = safe, description = "Lenses: " + safe.joinToString { it.name } +
                ". Without 50 MP photos: on Galaxy phones with an Exynos chip they can restart the phone.")
        }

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
            sizes.set(key, lens.rawSize.takeUnless { lens.unlistedSize })
            // A size typed in by hand on the camera's own lens stays.
            if (key != lens.cameraId) sizes.setCustomReaderSize(key, lens.rawSize.takeIf { lens.unlistedSize })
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
        names.finishSetup(routes)
    }
}
