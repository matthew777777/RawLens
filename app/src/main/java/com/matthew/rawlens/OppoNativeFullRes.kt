// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from SCAMERA's capture/OppoNativeFullRes.java (GPL-3.0): the measured PHY110
// NoRemosaic mode table, the generic full-size-mode fallback, and the engineer-camera
// session key. Not ported: SCAMERA's Offer/opModes/ispVariants/learn trial machinery and
// SHDR (device-trial logic that needs the OPPO/OnePlus/realme hardware to validate).

package com.matthew.rawlens

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.params.StreamConfigurationMap
import android.graphics.ImageFormat
import android.os.Build
import android.util.Size

/**
 * Full-resolution RAW without a hardware remosaic on OPPO / ColorOS phones (OnePlus, realme).
 *
 * Their Qualcomm HAL gives the sensor's own Quad/Tetra mosaic at full size (PHY110 tele
 * 8192x6144, main 16320x12288) when the session parameter
 * `com.oplus.engineercamera.agingtest.mode.select` (a byte) names that sensor's NoRemosaic
 * mode. The hidden telephotos are listed only to a whitelisted package ([TELE_PACKAGE]), so
 * this works alongside [PackageSpoof]. The HAL reports no statistics in this mode (AE stays
 * SEARCHING, neutral is NaN), so the capture path runs RawLens's own RAW AE and AWB — the same
 * forced-RAW path already used for the vivo 5x lens.
 *
 * Mirrors [XiaomiUltraRaw50]. Gated to the family + a per-device setting; inert otherwise.
 */
internal object OppoNativeFullRes {
    /** PHY110-measured package the Find X7 Ultra lists its telephotos to. */
    const val TELE_PACKAGE = "com.meitu.meiyancamera"

    /** The engineer-camera session/request key: a byte naming the sensor's NoRemosaic mode. */
    const val MODE_KEY = "com.oplus.engineercamera.agingtest.mode.select"

    /** The Qualcomm sensor-mode table characteristic, read by name (ids vary across models). */
    private const val TABLE_KEY = "org.quic.camera2.sensormode.info.SensorModeTable"

    /** OPPO and its ColorOS siblings: the Qualcomm HAL that has the engineer-camera key. */
    fun family(manufacturer: String? = Build.MANUFACTURER): Boolean =
        manufacturer != null && (manufacturer.equals("OPPO", true) ||
            manufacturer.equals("OnePlus", true) || manufacturer.equals("realme", true))

    fun supported(): Boolean = family()

    fun enabled(context: Context): Boolean = supported() && preferences(context).getBoolean("enabled", false)

    fun setEnabled(context: Context, enabled: Boolean) {
        preferences(context).edit().putBoolean("enabled", enabled).apply()
    }

    /**
     * A (model, camera, mode) whose full-size session delivered no capture result: OnePlus 13 cam 3/4 with the
     * table's first full mode (16 / 19) configured "ready", then nothing, then HAL error 4 after ~9 s, taking the
     * camera service down (other lenses "unknown device" for seconds; logcat 2026-12-09). Remembered per install.
     */
    fun hung(context: Context, cameraId: String?, mode: Int): Boolean =
        preferences(context).getBoolean(hungKey(cameraId, mode), false)

    fun markHung(context: Context, cameraId: String?, mode: Int) {
        preferences(context).edit().putBoolean(hungKey(cameraId, mode), true).apply()
    }

    private fun hungKey(cameraId: String?, mode: Int) = "hung_${Build.MODEL}_${cameraId}_$mode"

    private fun preferences(context: Context) =
        context.getSharedPreferences("oppo_native_fullres", Context.MODE_PRIVATE)

    /** A full-size reader (>= ~47 MP) opens a still-only session, like the Xiaomi path. */
    fun stillOnly(size: Size?): Boolean =
        supported() && size != null && size.width.toLong() * size.height >= 47_000_000L

    /**
     * The NoRemosaic mode byte for a camera: the PHY110's measured value, else the first
     * full-size mode the sensor-mode table lists after row 0 (the hardware-remosaic row).
     * -1 when none applies (the key is then not sent).
     */
    fun mode(cameraId: String?, characteristics: CameraCharacteristics? = null): Int {
        // Measured on the Find X7 Ultra only. Camera ids and mode numbers differ per model: on the
        // OnePlus 13 (CPH2653) camera 4 mode 19 is a binned 12.5 MP mode, which the HAL wrote
        // into the 50 MP buffer (top quarter data, rest black; logcat 2026-12-09).
        if (measured()) when (cameraId) {
            "2" -> return 35   // main, IMX06A
            "3" -> return 16   // ultra-wide, IMX882
            "4" -> return 19   // 3x, IMX890
            "5" -> return 17   // 6x, IMX858
        }
        return characteristics?.let { fullModes(table(it))?.firstOrNull() } ?: -1
    }

    /** Find X7 Ultra, both model numbers. */
    private val MEASURED_MODELS = setOf("PHY110", "PHY120")

    private fun measured(): Boolean = Build.MODEL.trim().uppercase() in MEASURED_MODELS

    /**
     * Operating mode of the full-size session: the X7 Ultra's measured modes run in vendor session mode
     * 0x9002; elsewhere the lens's own (refused = the opener's mode-0 fallback).
     */
    fun sessionMode(fallback: Int): Int = if (fallback == 0 && measured()) 0x9002 else fallback

    /** One log line per lens: the sensor-mode table rows (w x h @fps) for field diagnosis. */
    fun describeTable(characteristics: CameraCharacteristics): String {
        val t = table(characteristics) ?: return "none"
        if (t.size < 2) return "short"
        val count = t[0]; val stride = t[1]
        if (stride < 3 || t.size < 2 + count * stride) return "malformed"
        return (0 until count).joinToString(" ") { i ->
            "$i:${t[2 + i * stride]}x${t[3 + i * stride]}@${t[4 + i * stride]}"
        }
    }

    /** The table's largest mode size (>= 30 MP), whether or not a binned twin is listed. */
    fun tableFullSize(characteristics: CameraCharacteristics): Size? {
        val t = table(characteristics) ?: return null
        if (t.size < 2) return null
        val count = t[0]; val stride = t[1]
        if (stride < 3 || t.size < 2 + count * stride) return null
        return (0 until count).map { Size(t[2 + it * stride], t[3 + it * stride]) }
            .maxByOrNull { it.width.toLong() * it.height }
            ?.takeIf { it.width.toLong() * it.height >= 30_000_000L }
    }

    /** Reads the Qualcomm sensor-mode table characteristic by name; null if absent. */
    private fun table(characteristics: CameraCharacteristics): IntArray? {
        val key = CameraCharacteristics.Key(TABLE_KEY, IntArray::class.java)
        return runCatching { characteristics.get(key) }.getOrNull()
    }

    /**
     * {width, height, fps} of the table's largest size, then the indices (modes) of every row at
     * that size after row 0, but only when a binned row of the same size (half or a quarter a
     * side, Quad 2x2 / Tetra 4x4, within 2 %) also exists — i.e. a genuine full-size sensor mode.
     * Null otherwise. Faithful to SCAMERA's fullModes().
     */
    fun fullModes(table: IntArray?): IntArray? {
        if (table == null || table.size < 2) return null
        val count = table[0]
        val stride = table[1]
        if (count < 2 || stride < 3 || table.size < 2 + count * stride) return null
        var best = 0L
        var w = 0
        var h = 0
        var fps = 0
        for (i in 0 until count) {
            val mw = table[2 + i * stride]
            val mh = table[3 + i * stride]
            if (mw.toLong() * mh > best) { best = mw.toLong() * mh; w = mw; h = mh; fps = table[4 + i * stride] }
        }
        val modes = ArrayList<Int>()
        for (i in 1 until count) {
            if (table[2 + i * stride] == w && table[3 + i * stride] == h) modes.add(i)
        }
        if (modes.isEmpty() || w < 4000) return null
        var binned = false
        var i = 0
        while (i < count && !binned) {
            var b = 2
            while (b <= 4 && !binned) {
                binned = Math.abs(table[2 + i * stride] * b - w) <= w / 50 &&
                    Math.abs(table[3 + i * stride] * b - h) <= h / 50
                b += 2
            }
            i++
        }
        if (!binned) return null
        // modes first so mode() can take firstOrNull(); size kept for size() below.
        return (modes + listOf(w, h, fps)).toIntArray()
    }

    /** The full RAW size for the lens: the sensor-mode table's largest, else the reader list's. */
    fun size(characteristics: CameraCharacteristics, map: StreamConfigurationMap): Size? {
        fullModes(table(characteristics))?.let { full ->
            if (full.size >= 3) {
                val w = full[full.size - 3]
                val h = full[full.size - 2]
                if (w > 0 && h > 0) return Size(w, h)
            }
        }
        val sizes = buildList {
            addAll(map.getOutputSizes(ImageFormat.RAW_SENSOR).orEmpty())
            addAll(map.getHighResolutionOutputSizes(ImageFormat.RAW_SENSOR).orEmpty())
        }
        return sizes.maxByOrNull { it.width.toLong() * it.height }
    }

    /** The engineer-camera mode key as a vendor-key profile, both scopes (SCAMERA sent all). */
    fun requestKeys(cameraId: String?, characteristics: CameraCharacteristics? = null): VendorKeyProfile {
        val m = mode(cameraId, characteristics)
        if (m < 0) return VendorKeyProfile()
        return VendorKeyProfile(listOf(
            VendorKeyEntry(MODE_KEY, VendorKeyType.BYTE, VendorKeyScope.SESSION, m.toString()),
            VendorKeyEntry(MODE_KEY, VendorKeyType.BYTE, VendorKeyScope.REQUEST, m.toString()),
        ))
    }
}
