// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.matthew.rawlens.RootSensorScan.Candidate
import com.matthew.rawlens.RootSensorScan.Route

/**
 * Settings without root that phone owners say work, and that the general search does not reach by itself: session types, the
 * f-number, extra streams. Only names and numbers are known, nobody here has seen them work, so each is a try that the picture
 * has to prove. Numbered Qualcomm, vivo and OPPO modes are not here: [RootSensorScan] tries those on every phone that takes them.
 */
internal object ReportedSettings {
    const val WHY = "reported by owners"
    /** Can take the camera service down: after everything else. */
    const val RISKY = "reported by owners, can stop the camera service"
    /** The f-number the lens really had. */
    const val APERTURE = "android.lens.aperture"

    private const val SAMSUNG_FPS = "samsung.android.control.recordingMaxFps"
    private const val XIAOMI_CLIENT = "com.xiaomi.sessionparams.clientName"
    private const val XIAOMI_APERTURE_MODE = "com.xiaomi.lens.apertureMode"
    private const val XIAOMI_APERTURE = "com.xiaomi.lens.aperture"
    private const val XIAOMI_FIRST_APERTURE = "com.xiaomi.sessionparams.initAperture"
    private const val XIAOMI_MODULE = "xiaomi.app.module"
    private const val XIAOMI_HDR_RAW = "xiaomi.hdr.raw.enabled"
    private const val MOTO_APP = "com.lenovo.moto.clientapp.is_motcamera2"
    private const val MOTO_MODE = "com.lenovo.moto.clientapp.current_mode"
    private const val PIXEL_CAPTURE = "com.google.pixel.experimental2026.comiceMode"
    private const val PIXEL_APP = "com.google.internal.IsCameraApp1P"
    private const val QCOM_MODE = "${RootSensorScan.QCOM_CURRENT_MODE}.current_mode"

    /** Asked for by name, because phones do not list all of them. */
    val TAGS = listOf(SAMSUNG_FPS, XIAOMI_APERTURE_MODE, XIAOMI_APERTURE, XIAOMI_FIRST_APERTURE, XIAOMI_HDR_RAW, MOTO_MODE, PIXEL_CAPTURE, PIXEL_APP)

    /** Snapdragon Xiaomis: 12-bit on a Mi 11 Ultra, its 2x zoom, RAW on a 13 Ultra, something else on a Redmi Note 14 Pro+. */
    private val XIAOMI_SESSIONS = listOf(0x9008 to "12-bit", 0x9002 to "ISZ 2x", 0x900B to "session 900B", 0x900D to "session 900D")
    private val F_NUMBERS = listOf("2.8", "4.0")

    /** Pure. [model] = Build.MODEL. */
    fun candidates(i: RootSensorScan.Inputs, model: String): List<Candidate> = i.dump?.devices.orEmpty().flatMap { d ->
        val tags = i.dump?.vendorTags.orEmpty()
        val size = d.rawSizes.maxByOrNull { it.width.toLong() * it.height } ?: return@flatMap emptyList()
        val qualcomm = d.sensorModes.isNotEmpty() || QCOM_MODE in tags
        val out = ArrayList<Candidate>()
        fun key(name: String, type: VendorKeyType, value: String, vararg scopes: VendorKeyScope) =
            if (name in tags) scopes.map { VendorKeyEntry(name, type, it, value) } else emptyList()
        fun add(feature: String, route: Route, why: String = WHY, fps: Int = 0) {
            out += Candidate("HAL id ${d.id}", RootSensorScan.NO_MODE, "vendor setting", why, listOf(route), emptyList(), listOf(d.id), size, fps, feature = feature)
        }

        if (SAMSUNG_FPS in tags) add("60FPS", Route("session $SAMSUNG_FPS 60", key(SAMSUNG_FPS, VendorKeyType.INT_ARRAY, "60", SESSION)), fps = 60)

        // The main camera only: that is where they were seen, and each costs seconds.
        if (d.id == "0" && XIAOMI_CLIENT in tags) {
            val client = key(XIAOMI_CLIENT, VendorKeyType.STRING, "com.android.camera", SESSION)
            if (qualcomm) for ((type, feature) in XIAOMI_SESSIONS) add(feature, Route("session type 0x%x".format(type), client, operatingMode = type))
            if (XIAOMI_HDR_RAW in tags) add("14-bit", Route("session type 0x900c + $XIAOMI_HDR_RAW 1",
                client + key(XIAOMI_HDR_RAW, VendorKeyType.BYTE, "1", SESSION, REQUEST), operatingMode = 0x900C))
            if (XIAOMI_APERTURE_MODE in tags) for (f in F_NUMBERS) add("f/$f", Route("aperture f/$f", aperture(f).filter { it.name in tags }))
        }
        if (MOTO_APP in tags && MOTO_MODE in tags && qualcomm && d.facing?.contains("front", true) != true) add("DCG", Route("Motorola's own mode 1 beside an unused video stream",
            key(MOTO_APP, VendorKeyType.INT, "1", SESSION) + key(MOTO_MODE, VendorKeyType.INT, "1", SESSION), extras = listOf(Route.Extra(640, 480, encoder = true, filled = false))))
        // Any other set of streams stopped the camera service there, so only this phone and this lens.
        if (model.startsWith("Pixel 11 Pro") && "Fold" !in model && d.id == "4" && PIXEL_CAPTURE in tags && size.width == 4032 && size.height == 3024)
            add("DCG", Route("Pixel 11 Pro tele, sensor mode 13", key(PIXEL_CAPTURE, VendorKeyType.BYTE, "1", SESSION, REQUEST) +
                key(PIXEL_APP, VendorKeyType.BYTE, "1", SESSION, REQUEST),
                extras = listOf(Route.Extra(1920, 1080, encoder = false, filled = true), Route.Extra(4032, 3024, encoder = true, filled = true))), RISKY)
        out
    }

    /** Xiaomi's variable aperture: mode 1 stays the same at every f-number, the number itself goes out twice. */
    fun aperture(f: String): List<VendorKeyEntry> = listOf(
        VendorKeyEntry(XIAOMI_APERTURE_MODE, VendorKeyType.INT, REQUEST, "1"),
        VendorKeyEntry(XIAOMI_APERTURE, VendorKeyType.FLOAT, REQUEST, f),
        VendorKeyEntry(XIAOMI_FIRST_APERTURE, VendorKeyType.FLOAT, SESSION, f),
        VendorKeyEntry(XIAOMI_FIRST_APERTURE, VendorKeyType.FLOAT, REQUEST, f),
        VendorKeyEntry(XIAOMI_MODULE, VendorKeyType.INT, REQUEST, "167"),
        VendorKeyEntry(XIAOMI_CLIENT, VendorKeyType.STRING, SESSION, "com.android.camera"))

    /** Pure: null = [feature] is no f-number or the phone does not say; otherwise whether the lens has it now. */
    fun apertureReached(feature: String?, now: String?): Boolean? {
        val wanted = feature?.takeIf { it.startsWith("f/") }?.drop(2)?.toFloatOrNull() ?: return null
        return kotlin.math.abs((now?.trim()?.toFloatOrNull() ?: return null) - wanted) < 0.15f
    }

    private val SESSION = VendorKeyScope.SESSION
    private val REQUEST = VendorKeyScope.REQUEST
}
