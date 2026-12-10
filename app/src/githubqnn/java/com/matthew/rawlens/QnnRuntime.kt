// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import android.util.Log
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.Inflater

/**
 * Qualcomm Hexagon NPU runtime for LK-R's in-loop UNet (GitHub build only; F-Droid has no copy of this file).
 *
 * The QNN libraries are Qualcomm's (proprietary, "Qualcomm AI Hub Model License") and are not shipped in the APK:
 * on a Snapdragon phone, on an unmetered network, the app fetches only the files this phone needs (~43 MB:
 * core, the on-device model compiler, this Hexagon generation's DSP library) straight from Maven Central
 * (com.qualcomm.qti:qnn-runtime), with HTTP range requests into the AAR, and keeps each file only if its SHA-256
 * matches the pinned value. The native merge links them into LiteRT's Qualcomm dispatch folder
 * (lkrl_unet.cpp); until they are there, the UNet runs on Vulkan.
 */
object QnnRuntime {
    private const val TAG = "QnnRuntime"
    private const val VERSION = "2.52.0"
    private const val AAR = "https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/$VERSION/qnn-runtime-$VERSION.aar"

    /** SHA-256 of jni/arm64-v8a/<name> in qnn-runtime-2.52.0.aar (computed 2026-12-05). */
    private val SHA256 = mapOf(
        "libQnnHtp.so" to "10cefeda0429dd2ebe022d1b7e026ca6b04c2e7245c14d292b1ac93bc2a49a4b",
        "libQnnHtpPrepare.so" to "6197d31a0ae498d88e9ee70e922662c408f5b0c517cf0e475ed70e503e36c239",
        "libQnnSystem.so" to "dfad964db348edb8c2f1b5c663029e8a4b3220fe547742de7429a9c172f8c3fd",
        "libQnnHtpV68Skel.so" to "29f3ce85d4ae7d1a3c5e810b64b7170d588e237544eb33a8bf2b6512e0a9418d",
        "libQnnHtpV68Stub.so" to "9599b5a8229df026ff3becfcd74875ba42e1a879fefb874a5548c73ce9c8850c",
        "libQnnHtpV69Skel.so" to "69833dae685415d432a4b72c7538660e69e573bf21399e97b3202e22b956c38b",
        "libQnnHtpV69Stub.so" to "92423d6771148752c33826639742b054b35a1796d78c100be5595dcf777acd77",
        "libQnnHtpV73Skel.so" to "3c35288c0179311ae943ef9b65c1f166d973937450077925dc789afb43e8a41f",
        "libQnnHtpV73Stub.so" to "0a670eb1aa05a60b2a0449c5af873723b7879337712f9d253691f8ecfa021134",
        "libQnnHtpV75Skel.so" to "f6f6d9c0130ad13a47ea6693143baa62569bbaa35e0f7b5c5365782046d76d70",
        "libQnnHtpV75Stub.so" to "ed5584de3c74901a74aca989aeab4081a67e22f9fb6cfcc34a56e8efb4441a5e",
        "libQnnHtpV79Skel.so" to "3c65767ae10b2638be5e6893f284fd410ae76b0fa53ec617817c2ee3b91261ab",
        "libQnnHtpV79Stub.so" to "f0190e56f2069ad27f88b7b4d22482942da1258da9f7a54a568cdb4d4e387ae3",
        "libQnnHtpV81Skel.so" to "6779807367876702654a0101933f8a39c05610c37e7ddead2c4928d27de989d6",
        "libQnnHtpV81Stub.so" to "510c62597b69f10118dff4311cc9f7e36d5069a616ef7bee6d60866544043f3b",
        "libQnnHtpV85Skel.so" to "3535b31dfbcd2d79c748207a204d5826b8761f4499421ea90ea4b06ff6366e14",
        "libQnnHtpV85Stub.so" to "6824062449dd104ffb6758c1bd4894f19fa0fe4f4d5815eb448eb88c7bd66502",
    )

    /** Hexagon HTP generations this QNN release ships a DSP library for, newest first. */
    private val SHIPPED = intArrayOf(85, 81, 79, 75, 73, 69, 68)

    /**
     * Fast path only: SoC model or board platform codename -> HTP generation. Phones not listed here still get the
     * NPU through the vendor DSP library scan or the version ladder ([pick]); a wrong entry heals the same way.
     */
    private val ARCH = mapOf(
        "SM8350" to 68, "SM7325" to 68, "SM7350" to 68, "SM7315" to 68,
        "SM8450" to 69, "SM8475" to 69, "SM7450" to 69, "SM7475" to 69,
        "SM8550" to 73, "SM8635" to 73, "SM7550" to 73, "SM7635" to 73, "SM6450" to 73, "SM7435" to 73,
        "SM8650" to 75, "SM7675" to 75,
        "SM8750" to 79, "SM8735" to 79, "SM7750" to 79,
        "SM8850" to 81, "SM8845" to 81,
        // ro.board.platform codenames (Samsung / OEM builds that report odd SOC_MODEL strings)
        "lahaina" to 68, "yupik" to 68, "taro" to 69, "cape" to 69, "ukee" to 69,
        "kalama" to 73, "crow" to 73, "cliffs" to 73, "pineapple" to 75, "sun" to 79, "canoe" to 81,
    )

    private val running = AtomicBoolean(false)

    private fun qualcomm(): Boolean = Build.VERSION.SDK_INT >= 31 &&
        (Build.SOC_MANUFACTURER.equals("QTI", true) || Build.SOC_MANUFACTURER.equals("Qualcomm", true))

    private fun prop(name: String): String = runCatching {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java).invoke(null, name) as String
    }.getOrDefault("")

    /**
     * The phone's own Hexagon generation from the vendor's DSP libraries: OEM camera / AI blobs in the DSP search
     * folders carry it in their names (libQnnHtpV79Skel.so, libSnpeHtpV73Skel.so ...). No table: works on SoCs
     * released after this build. Null when nothing readable names one.
     */
    private fun vendorArch(): Int? {
        val dirs = listOf("/vendor/lib/rfsa/adsp", "/vendor/dsp/cdsp", "/vendor/dsp", "/odm/lib/rfsa/adsp",
            "/vendor/lib/rfsa/dsp", "/system/lib/rfsa/adsp", "/vendor/dsp/adsp")
        val re = Regex("(?i)htp_?v(\\d{2,3})")
        val seen = HashMap<Int, Int>()
        for (d in dirs) runCatching {
            File(d).list()?.forEach { name -> re.find(name)?.groupValues?.get(1)?.toIntOrNull()?.let { seen[it] = (seen[it] ?: 0) + 1 } }
        }
        // Most files win (a vendor rarely ships a second generation), ties -> newer.
        return seen.entries.maxWithOrNull(compareBy<Map.Entry<Int, Int>> { it.value }.thenBy { it.key })?.key
    }

    private fun tableArch(): Int? {
        val model = Build.SOC_MODEL.uppercase().trim()
        ARCH[model]?.let { return it }
        // SM8350-AC, SM8650P, SM7325-AE ...: the SM<digits> stem
        Regex("^(SM\\d{4})").find(model)?.groupValues?.get(1)?.let { stem -> ARCH[stem]?.let { return it } }
        for (key in listOf("ro.board.platform", "ro.soc.model", "ro.hardware.chipname")) {
            val v = prop(key).trim()
            ARCH[v.lowercase()]?.let { return it }
            ARCH[v.uppercase()]?.let { return it }
        }
        return null
    }

    /** Ladder state in the runtime folder: "arch=<n> source=<s> tried=<a,b> strikes=<k>". */
    private class State(var arch: Int, var source: String, val tried: MutableSet<Int>, var strikes: Int) {
        override fun toString() = "arch=$arch source=$source tried=${tried.joinToString(",")} strikes=$strikes"
    }

    private fun stateFile(context: Context) = File(dir(context), "arch.txt")

    private fun readState(context: Context): State? = runCatching {
        val m = stateFile(context).readText().trim().split(' ').associate { it.substringBefore('=') to it.substringAfter('=') }
        State(m.getValue("arch").toInt(), m["source"] ?: "?",
            m["tried"].orEmpty().split(',').mapNotNull { it.toIntOrNull() }.toMutableSet(), m["strikes"]?.toIntOrNull() ?: 0)
    }.getOrNull()

    private fun writeState(context: Context, st: State) {
        dir(context).mkdirs(); stateFile(context).writeText(st.toString())
    }

    /**
     * This phone's HTP generation: vendor DSP libraries, then the table, then the newest shipped one (the ladder steps
     * down on failure). 0 = every shipped generation failed here: stay on Vulkan.
     */
    private fun pick(context: Context): State? {
        if (!qualcomm()) return null
        readState(context)?.let { return it }
        val v = vendorArch(); val t = tableArch()
        val st = when {
            v != null && v in SHIPPED -> State(v, "vendor", mutableSetOf(), 0)
            t != null -> State(t, "table", mutableSetOf(), 0)
            else -> State(SHIPPED[0], "ladder", mutableSetOf(), 0)
        }
        Log.i(TAG, "Hexagon generation V${st.arch} from ${st.source} (soc=${Build.SOC_MODEL} vendorDsp=V${v ?: "-"} table=V${t ?: "-"})")
        writeState(context, st)
        return st
    }

    /** Reads the native NPU failure marker: two app starts that both failed -> next untried generation. */
    private fun advance(context: Context, st: State) {
        val marker = File(dir(context), "npu_failed")
        if (!marker.isFile || st.arch == 0) return
        val why = runCatching { marker.readText().trim().lines().last() }.getOrDefault("?")
        marker.delete()
        st.strikes++
        if (st.strikes < 2) { Log.w(TAG, "Hexagon V${st.arch} NPU compile failed once ($why); retrying next start"); writeState(context, st); return }
        st.tried += st.arch
        listOf("libQnnHtpV${st.arch}Stub.so", "libQnnHtpV${st.arch}Skel.so").forEach { File(dir(context), it).delete() }
        val next = SHIPPED.firstOrNull { it !in st.tried } ?: 0
        Log.w(TAG, "Hexagon V${st.arch} (${st.source}) failed twice ($why) -> " + if (next == 0) "no generation left, Vulkan" else "trying V$next")
        st.arch = next; st.source = "ladder"; st.strikes = 0
        writeState(context, st)
    }

    private fun needed(arch: Int) = listOf("libQnnHtp.so", "libQnnSystem.so", "libQnnHtpPrepare.so", "libQnnHtpV${arch}Stub.so", "libQnnHtpV${arch}Skel.so")

    private fun dir(context: Context) = File(context.filesDir, "qnn/$VERSION")

    /** The folder with this phone's verified QNN files, or null (not Snapdragon, not downloaded yet, or none works). */
    @JvmStatic
    fun readyDir(context: Context): String? {
        val st = pick(context) ?: return null
        advance(context, st)
        if (st.arch == 0) return null
        val d = dir(context)
        return if (needed(st.arch).all { File(d, it).isFile }) d.absolutePath else null
    }

    /** Starts the background download when this phone needs it and the network is unmetered. */
    @JvmStatic
    fun ensureAsync(context: Context) {
        val a = pick(context)?.arch?.takeIf { it != 0 } ?: return
        if (readyDir(context) != null || !unmetered(context) || !running.compareAndSet(false, true)) return
        Thread({
            try {
                download(dir(context), needed(a).filter { !File(dir(context), it).isFile })
                Log.i(TAG, "Hexagon V$a runtime ready (next app start uses the NPU)")
            } catch (e: Exception) {
                Log.w(TAG, "Hexagon runtime download failed: $e")
            } finally {
                running.set(false)
            }
        }, "QnnRuntime").apply { priority = Thread.MIN_PRIORITY; isDaemon = true }.start()
    }

    /** Device test hook: fetch + verify the named files into [out] (any SoC). */
    @JvmStatic
    fun downloadForTest(out: File, names: List<String>) = download(out, names)

    private fun unmetered(context: Context): Boolean {
        val cm = context.getSystemService(ConnectivityManager::class.java) ?: return false
        val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    private fun range(from: Long, to: Long): ByteArray {
        val c = URL(AAR).openConnection() as HttpURLConnection
        try {
            c.connectTimeout = 15000; c.readTimeout = 30000
            c.setRequestProperty("Range", "bytes=$from-$to")
            check(c.responseCode == 206) { "HTTP ${c.responseCode}" }
            return c.inputStream.use { it.readBytes() }
        } finally { c.disconnect() }
    }

    private fun totalSize(): Long {
        val c = URL(AAR).openConnection() as HttpURLConnection
        try {
            c.requestMethod = "HEAD"; c.connectTimeout = 15000
            check(c.responseCode == 200) { "HTTP ${c.responseCode}" }
            return c.contentLengthLong
        } finally { c.disconnect() }
    }

    private fun u16(b: ByteArray, o: Int) = (b[o].toInt() and 0xff) or ((b[o + 1].toInt() and 0xff) shl 8)
    private fun u32(b: ByteArray, o: Int) = u16(b, o).toLong() or (u16(b, o + 2).toLong() shl 16)

    private data class Entry(val method: Int, val csize: Long, val size: Long, val local: Long)

    /** Reads the AAR's zip central directory with range requests and extracts the named arm64 entries. */
    private fun download(out: File, names: List<String>) {
        out.mkdirs()
        val total = totalSize()
        val tailLen = minOf(total, 65557L)
        val tail = range(total - tailLen, total - 1)
        var e = tail.size - 22
        while (e >= 0 && u32(tail, e) != 0x06054b50L) e--
        check(e >= 0) { "no zip end record" }
        val cdSize = u32(tail, e + 12); val cdOff = u32(tail, e + 16)
        val cd = range(cdOff, cdOff + cdSize - 1)
        val want = names.associateBy { "jni/arm64-v8a/$it" }
        val found = HashMap<String, Entry>()
        var p = 0
        while (p + 46 <= cd.size && u32(cd, p) == 0x02014b50L) {
            val n = u16(cd, p + 28); val x = u16(cd, p + 30); val k = u16(cd, p + 32)
            val name = String(cd, p + 46, n, Charsets.UTF_8)
            want[name]?.let { found[it] = Entry(u16(cd, p + 10), u32(cd, p + 20), u32(cd, p + 24), u32(cd, p + 42)) }
            p += 46 + n + x + k
        }
        for (name in names) {
            val en = found[name] ?: error("$name not in the AAR")
            val lh = range(en.local, en.local + 29)
            val data0 = en.local + 30 + u16(lh, 26) + u16(lh, 28)
            // Streamed to disk (libQnnHtpPrepare.so is 85 MB unpacked), hashed on the way.
            val md = MessageDigest.getInstance("SHA-256")
            val tmp = File(out, "$name.part")
            val c = URL(AAR).openConnection() as HttpURLConnection
            var written = 0L
            try {
                c.connectTimeout = 15000; c.readTimeout = 30000
                c.setRequestProperty("Range", "bytes=$data0-${data0 + en.csize - 1}")
                check(c.responseCode == 206) { "HTTP ${c.responseCode}" }
                val raw = c.inputStream
                val src = when (en.method) { 0 -> raw; 8 -> java.util.zip.InflaterInputStream(raw, Inflater(true), 65536); else -> error("$name: zip method ${en.method}") }
                src.use { input -> tmp.outputStream().use { o ->
                    val buf = ByteArray(65536)
                    while (true) { val r = input.read(buf); if (r < 0) break; md.update(buf, 0, r); o.write(buf, 0, r); written += r }
                } }
            } finally { c.disconnect() }
            val sha = md.digest().joinToString("") { "%02x".format(it) }
            if (written != en.size || sha != SHA256[name]) { tmp.delete(); error("$name: size/SHA-256 mismatch") }
            check(tmp.renameTo(File(out, name))) { "$name: rename" }
            Log.i(TAG, "$name: ${written / 1024} KB verified")
        }
    }
}
