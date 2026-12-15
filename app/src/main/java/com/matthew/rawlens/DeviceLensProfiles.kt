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
 * is from the rawr fork patch "s26-ultra-on-debug" (base 88d77f5b, profile version 14). The POCO F7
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
        /** Drained stream beside the RAW-only viewfinder (S26 Ultra ultra-wide, routed through camera 20). */
        val companion: PrivateStream? = null,
        /** Fixed RAW preview FPS for this lens (0 = the camera's default policy). */
        val rawPreviewFps: Int = 0,
        /** Vendor session operating mode of this lens's session (0 = default). */
        val operatingMode: Int = 0,
    )

    /** GPU-only stream nobody reads; [useCase] is a Camera2 (vendor) stream use case. */
    data class PrivateStream(
        val width: Int, val height: Int, val useCase: Long,
        /** Reader format; PRIVATE (GPU-drained dummy) unless a real stream is needed (Xiaomi AF). */
        val format: Int = android.graphics.ImageFormat.PRIVATE,
    )

    /** rawr's full-size photo stream: the viewfinder stays binned, stills fill a second RAW16 output. */
    data class Photo(
        val width: Int,
        val height: Int,
        /** Photos get a session of their own (X200 Ultra); otherwise a decision frame precedes them (X300 Ultra). */
        val separateSession: Boolean,
        /** Int32 keys on the session and every request. */
        val keys: List<Pair<String, Int>> = emptyList(),
        /** Int32 keys on the still (and, with a decision frame, on that). */
        val stillKeys: List<Pair<String, Int>> = emptyList(),
        val buffers: Int = 4,
        /** Same-colour block of the frame: 1 Bayer, 2 quad, 4 (stored as 2x2 sums at half size). */
        val block: Int = 1,
        /** Camera2 CFA code when the photo's order must be stated. */
        val colourOrder: Int? = null,
        /** ImageFormat of the photo reader (OPPO: RAW10 with CPU usage, rawr usage 0x3). */
        val format: Int = android.graphics.ImageFormat.RAW_SENSOR,
        /** Typed keys on the session parameters only (rawr scope "session"). */
        val sessionEntries: List<VendorKeyEntry> = emptyList(),
        /** vivo's companion decision frame and per-still ids; OPPO takes the still directly. */
        val vivoStill: Boolean = true,
        /** Typed keys for the photo session (SESSION scope) and its requests (REQUEST scope). */
        val stillEntries: List<VendorKeyEntry> = emptyList(),
        /** Vendor stream use case of the photo output; 0 = none. */
        val useCase: Long = 0L,
        /** Separate session only: stream that repeats beside the photo output, [settleMs] before the still. */
        val preview: PrivateStream? = null,
        val settleMs: Long = 0L,
        /**
         * PhotonVidCam (feature_test, 9cf85a4d): one session with the ISP preview and the photo output. The still
         * follows the running preview, so focus and OIS are settled; as the first frame of a [separateSession] it
         * came out blurred (X200 Ultra testers, rawr too). Refused by the HAL = the separate session.
         */
        val live: Boolean = false,
        /** Save a buffer the HAL filled from a binned mode at its real (quarter) size, never as full-size (POCO F7 H stills). */
        val binnedGuard: Boolean = false,
    ) {
        val cpuReadable: Boolean get() = format == android.graphics.ImageFormat.RAW10
        val megapixels: Int get() = Math.round(width.toLong() * height / 1e6 / 10).toInt() * 10
        /** 2x2 sums multiply the levels. */
        val levelScale: Double get() = if (block == 4) 4.0 else 1.0

        fun profile(): VendorKeyProfile = VendorKeyProfile(keys.flatMap { (name, value) ->
            VendorKeyScope.entries.map { VendorKeyEntry(name, VendorKeyType.INT, it, value.toString()) }
        } + sessionEntries)

        /** Names the session must accept. */
        val sessionKeyNames: List<String> get() = keys.map { it.first } + sessionEntries.map { it.name }
        fun scoped(scope: VendorKeyScope): VendorKeyProfile = VendorKeyProfile(stillKeys.map { (name, value) ->
            VendorKeyEntry(name, VendorKeyType.INT, scope, value.toString())
        } + stillEntries.filter { it.scope == scope })
    }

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
    private fun oppoPhoto(width: Int, height: Int, mode: Int) = Photo(width, height, separateSession = false,
        stillKeys = listOf(OPPO_MODE to mode), buffers = 2, block = 2,
        format = android.graphics.ImageFormat.RAW10, vivoStill = false,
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

    /** Xiaomi full-resolution RAW stream use case (PhotonCamera/rawr photo streams). */
    private const val XIAOMI_FULL_RES_RAW_USE_CASE = 0x80103L

    private const val SAMSUNG_RAW_USE_CASE = 131072L
    private const val SAMSUNG_PREVIEW_USE_CASE = 65536L
    private val SAMSUNG_COMPANION = PrivateStream(1920, 1440, SAMSUNG_PREVIEW_USE_CASE)

    /** S26 Ultra 50 MP through a physical camera of logical 20: without the preview the buffer stays a quarter full. */
    private fun samsungPhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 2,
        stillKeys = listOf(
            "samsung.android.control.shootingMode" to 39,
            "samsung.android.control.adaptivePixelMode" to 0),
        useCase = SAMSUNG_RAW_USE_CASE, preview = SAMSUNG_COMPANION, settleMs = 100L)

    /** Main camera: rawr streams this session live; here the same streams and keys run for the photo only. */
    private fun samsungMainPhoto() = Photo(8160, 6120, separateSession = true, vivoStill = false, buffers = 2,
        stillKeys = listOf(
            "samsung.android.control.shootingMode" to 39,
            "samsung.android.lens.opticalStabilizationOperationMode" to 0),
        stillEntries = listOf(
            VendorKeyEntry("samsung.android.sensor.pixelMode", VendorKeyType.BYTE, VendorKeyScope.SESSION, "0"),
            VendorKeyEntry("samsung.android.sensor.pixelMode", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "0"),
            VendorKeyEntry("samsung.android.sensor.streamType", VendorKeyType.INT, VendorKeyScope.REQUEST, "0")),
        useCase = SAMSUNG_RAW_USE_CASE, preview = PrivateStream(1440, 1080, SAMSUNG_PREVIEW_USE_CASE), settleMs = 800L)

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
                Lens("14", "4", null, null, emptyList(), 64.0, 1023.0),
                Lens("35", "3", null, "4096x3072", emptyList(), 64.0, 1023.0),
                Lens("85", "5", null, "4080x3072", emptyList(), 64.0, 1023.0),
                Lens("H14", "4", null, null, emptyList(), 64.0, 1023.0, x200Photo(8192, 6144, 0)),
                Lens("H35", "3", null, "4080x3064", emptyList(), 64.0, 1023.0, x200Photo(8192, 6144, 13)),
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
            description = "Standard lenses, 2x / 6x / 20x in-sensor crops and H = 50 MP native Quad RAW " +
                "single photos, remosaiced by RawLens. RAW10, no root needed.",
            models = setOf("CPH2841", "PMA110", "PMA120"),
            lenses = listOf(
                Lens("0.6x", "3", "RAW10", "4096x3072"),
                Lens("1x", "2", "RAW10", "4080x3064"),
                Lens("3x", "4", "RAW10", "4096x3072"),
                Lens("10x", "5", "RAW10", "4096x3072"),
                Lens("H0.6", "3", "RAW10", "4096x3072", photo = oppoPhoto(8192, 6144, 5)),
                Lens("H1x", "2", "RAW10", "4080x3064", photo = oppoPhoto(8160, 6128, 13)),
                Lens("H3x", "4", "RAW10", "4096x3072", photo = oppoPhoto(8192, 6144, 8)),
                Lens("H10x", "5", "RAW10", "4096x3072", photo = oppoPhoto(8192, 6144, 25)),
                // rawr in-sensor crops: Quad frames, remosaiced by QuadCrop. RAW10 (rawr RAW16) so
                // the viewfinder remosaics its own unpacked copy.
                Lens("2x", "2", "RAW10", "4080x3064", requestKeys = listOf(OPPO_MODE to 15), quad = true),
                Lens("6x", "4", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 45), quad = true),
                Lens("20x", "5", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 9), quad = true),
            ),
            previewIntent = true,
        ),
        // rawr oppo_x8u (26e9ff1). F1x (needs mirror) and H1x (50 MP photo stream) left out.
        Profile(
            id = "oppo_x8u",
            name = "OPPO Find X8 Ultra",
            description = "Standard lenses plus 2x / 6x / 12x vendor sensor-mode lenses, RAW10. No root needed.",
            models = setOf("PKJ110"),
            lenses = listOf(
                Lens("0.6x", "3", "RAW10", "4096x3072"),
                Lens("1x", "2", "RAW10", "4096x3072"),
                Lens("3x", "4", "RAW10", "4096x3072"),
                Lens("5.7x", "5", "RAW10", "4096x3072"),
                Lens("2x", "2", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 5)),
                Lens("6x", "4", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 22)),
                Lens("12x", "5", "RAW10", "4096x3072", requestKeys = listOf(OPPO_MODE to 5)),
            ),
        ),
        Profile(
            id = "poco_f7",
            name = "POCO F7",
            description = "Main camera sensor modes: 1x = 12.5 MP binned, H1x = 50 MP (8192x6144) photos " +
                "beside the live viewfinder (single, or merged LK-R/MFSR bursts when a merge engine is on), " +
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
            models = setOf("SM-S948B", "SM-S948U", "SM-S948U1", "SM-S948N", "SM-S948W", "SM-S9480", "SM-S948E"),
            lenses = listOf(
                Lens("0.6x", "20/58", rawSize = "4080x3060", companion = SAMSUNG_COMPANION),
                Lens("1x", "0", rawSize = "4080x3060"),
                Lens("3x", "52", rawSize = "3648x2736"),
                Lens("5x", "54", rawSize = "4080x3060"),
                Lens("H0.6", "20/58", rawSize = "4080x3060", photo = samsungPhoto(), companion = SAMSUNG_COMPANION),
                Lens("H1x", "0", rawSize = "4080x3060", photo = samsungMainPhoto()),
                Lens("H5x", "20/54", rawSize = "4080x3060", photo = samsungPhoto(), companion = SAMSUNG_COMPANION),
            ),
        ),
    )

    /** Companion stream of the profile's lenses on this route, full-size or not. */
    fun companion(cameraId: String?, model: String = Build.MODEL): PrivateStream? =
        matching(model).flatMap { it.lenses }.firstOrNull { it.cameraId == cameraId && it.companion != null }?.companion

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
        val lenses = matching(model, device).flatMap(::plan).filter { (lens, _) -> lens.photo != null && lens.cameraId == cameraId }
        lenses.firstOrNull { it.second == key }?.let { return it.first }
        // The native-Quad twin added by a successful probe: not in the static plan.
        matching(model, device).firstNotNullOfOrNull { profile ->
            nativeQuadLens(profile)?.takeIf {
                it.cameraId == cameraId && VirtualLens.settingsKeyOf(virtualId(profile, it)) == key
            }
        }?.let { return it }
        val (w, h) = customSize?.split('x')?.mapNotNull(String::toLongOrNull)?.takeIf { it.size == 2 } ?: return null
        return lenses.map { it.first }.firstOrNull { lens ->
            val pixels = lens.photo!!.width.toLong() * lens.photo.height
            w * h in pixels * 9 / 10..pixels * 11 / 10
        }
    }

    /** A matching profile asks for the PREVIEW capture intent on live RAW requests ([Profile.previewIntent]). */
    fun previewIntent(model: String = Build.MODEL): Boolean = matching(model).any { it.previewIntent }

    /** See [Profile.templateOis]. */
    fun templateOis(model: String = Build.MODEL): Boolean = matching(model).any { it.templateOis }

    /** The profile's Quad crop lens on this route, if any. */
    fun quadLens(cameraId: String?, key: String?, model: String = Build.MODEL): Lens? =
        matching(model).flatMap(::plan).firstOrNull { (lens, k) -> lens.quad && lens.cameraId == cameraId && k == key }?.first

    /**
     * Settings key per lens: the first lens on a camera ID uses the route
     * itself, later ones a profile virtual lens on it. Pure, unit-tested.
     */
    fun plan(profile: Profile): List<Pair<Lens, String>> {
        val seen = mutableSetOf<String>()
        return profile.lenses.map { lens ->
            val key = if (seen.add(lens.cameraId)) lens.cameraId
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
        plan(profile).forEach { (lens, key) ->
            if (key != lens.cameraId) {
                virtuals.save(VirtualLens(virtualId(profile, lens), lens.cameraId,
                    zoom = lens.name.take(VirtualLens.MAX_ZOOM), tag = "",
                    description = "${profile.name} · ${lens.name}"))
            } else {
                names.setName(lens.cameraId, lens.name)
            }
            sizes.set(key, lens.rawSize)
            formats.set(key, lens.rawFormat)
            if (lens.sessionKeys.isEmpty() && lens.requestKeys.isEmpty() &&
                lens.rawPreviewFps == 0 && lens.operatingMode == 0) vendor.clear(key)
            else vendor.save(key, VendorKeyProfile(lens.sessionKeys.map { (tag, value) ->
                VendorKeyEntry(tag, VendorKeyType.INT, VendorKeyScope.SESSION, value.toString())
            } + lens.requestKeys.map { (tag, value) ->
                VendorKeyEntry(tag, VendorKeyType.INT, VendorKeyScope.REQUEST, value.toString())
            }, operatingMode = lens.operatingMode, rawPreviewFps = lens.rawPreviewFps))
            val current = levels.get(key)
            levels.save(key, current.copy(
                blackLevels = lens.black?.let { b -> List(4) { b } },
                whiteLevel = lens.white,
            ))
        }
        val routes = profile.lenses.map { it.cameraId }.distinct()
        names.setOrder(routes)
        context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putStringSet(MainActivity.KEY_SELECTED_LENSES, routes.toSet())
            .putBoolean(MainActivity.KEY_LENS_SETUP_COMPLETE, true)
            .apply()
    }
}
