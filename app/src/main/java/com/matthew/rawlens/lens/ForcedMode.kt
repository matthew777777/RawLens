// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Build
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit

/**
 * Runs a Qualcomm sensor in a chosen mode through CamX's debug property, for modes no app request reaches: the 48 MP photos
 * of the Motorola Signature ([LensPhoto.rootMode]) and the 14-bit test of RawLens Probe. It changes two things as root:
 * a property that is not persistent (a restart clears it) and a restart of the camera provider.
 *
 * [GUARD] runs apart from the app and puts the old value back when the test says so, when the app is gone or
 * when time is up, whichever comes first.
 */
internal class ForcedMode(private val dir: File, private val pid: Int = android.os.Process.myPid()) {
    class Phone(val service: String, val known: List<String>)

    /** What must be true before anything is touched; throws with a reason otherwise. */
    fun check(): Phone {
        val out = su(CHECK)
        if ("root yes" !in out) throw IOException("root was refused")
        fun all(key: String) = out.lines().filter { it.startsWith("$key ") }.map { it.removePrefix("$key ").trim() }.distinct()
        val known = all("setting")
        if (known.none { it.equals(SETTING, ignoreCase = true) })
            throw IOException("this camera software has no $SETTING setting" + if (known.isEmpty()) "" else " (only ${known.joinToString()})")
        val service = all("service").firstOrNull { NAME.matches(it) } ?: throw IOException("the camera provider service was not found")
        return Phone(service, known)
    }

    /** Starts the guard; nothing may be forced before it stands. */
    fun arm(phone: Phone) {
        dir.deleteRecursively(); dir.mkdirs()
        File(dir, "guard.sh").writeText(GUARD)
        su("${env(phone.service)} setsid sh '$dir/guard.sh' </dev/null >/dev/null 2>&1 &")
        if (!wait(ARM_S) { File(dir, "armed").exists() }) throw IOException("the safety helper did not start")
    }

    fun force(phone: Phone, mode: Int) {
        val out = su(env(phone.service) + "\n" + FORCE.replace("%MODE%", "$mode"))
        if ("forced $mode" !in out) throw IOException("could not set the mode: ${out.trim().takeLast(200)}")
    }

    /** True once the old value is back and the camera provider was restarted with it. */
    fun release(): Boolean {
        if (!File(dir, "armed").exists()) return true
        File(dir, "done").createNewFile()
        return wait(RESTORE_S) { File(dir, "restored").exists() }
    }

    /** The camera software's own account of a crash: its part of the system log and its crash reports. */
    fun crashReport(into: File) {
        into.mkdirs()
        su("J='$into'; UID_=${android.os.Process.myUid()}\n$REPORT")
    }

    private fun env(service: String) = "D='$dir' APP=$pid SVC='$service' PROP='$PROPERTY' LIMIT=$LIMIT_S"

    private fun wait(seconds: Int, ready: () -> Boolean): Boolean {
        repeat(seconds * 5) { if (ready()) return true; Thread.sleep(200) }
        return ready()
    }

    private fun su(script: String): String {
        val p = ProcessBuilder("su", "-c", script).redirectErrorStream(true).start()
        val text = StringBuffer()
        val reader = Thread({ runCatching { p.inputStream.bufferedReader().forEachLine { text.append(it).append('\n') } } }, "forced-mode-su")
        reader.start()
        if (!p.waitFor(SU_S, TimeUnit.SECONDS)) { p.destroy(); throw IOException("root did not answer") }
        reader.join(500)
        return text.toString()
    }

    companion object {
        const val SETTING = "overrideForceSensorMode"
        const val PROPERTY = "vendor.debug.camera.$SETTING"
        /** Motorola Signature main sensor's modes by driver label: 4 = DCG 4000x3000, 3 = the same without DCG, 5 = 16:9, 0 = 8000x6000; and its camera id. */
        val MODES = listOf(4, 3, 5, 0)
        const val DCG = 4
        const val CAMERA = "2"
        const val LIMIT_S = 240
        /** The camera provider needs this long after a restart. */
        const val PROVIDER_MS = 2500L
        private const val ARM_S = 10
        private const val RESTORE_S = 25
        private const val SU_S = 60L
        private val NAME = Regex("[A-Za-z0-9._-]+")

        fun offered(device: String? = Build.DEVICE, model: String? = Build.MODEL): Boolean =
            device.equals("vantage", ignoreCase = true) || model.equals("motorola signature", ignoreCase = true)

        val CHECK = """
            [ "${'$'}(id -u)" = 0 ] && echo "root yes"
            grep -hE '^service .*camera\.provider' /vendor/etc/init/*.rc /odm/etc/init/*.rc 2>/dev/null | while read -r a name rest; do
              [ "${'$'}(getprop init.svc.${'$'}name)" = running ] && echo "service ${'$'}name"
            done
            # CamX looks settings up by hash; only its settings library still has the names.
            for f in /vendor/lib64/com.qti.settings*.so /odm/lib64/com.qti.settings*.so; do
              grep -aoiE 'overrideforcesensormode[a-z0-9_]*' "${'$'}f" 2>/dev/null
            done | sort -u | sed 's/^/setting /'
        """.trimIndent()

        /** Own session and cgroup: Android ends everything in the app's cgroup together with the app. */
        val GUARD = """
            echo ${'$'}${'$'} > /sys/fs/cgroup/cgroup.procs 2>/dev/null
            old="${'$'}(getprop "${'$'}PROP")"
            : > "${'$'}D/armed"; chmod 666 "${'$'}D/armed"
            n=0
            while [ ${'$'}n -lt ${'$'}LIMIT ] && [ ! -e "${'$'}D/done" ] && [ -d "/proc/${'$'}APP" ]; do sleep 1; n=${'$'}((n+1)); done
            # From here on nothing may be forced any more.
            : > "${'$'}D/closed"
            sleep 1
            setprop "${'$'}PROP" "${'$'}old"
            setprop ctl.restart "${'$'}SVC"
            [ "${'$'}(getprop "${'$'}PROP")" = "${'$'}old" ] && : > "${'$'}D/restored"
            chmod 666 "${'$'}D"/* 2>/dev/null
        """.trimIndent()

        val FORCE = """
            [ -e "${'$'}D/armed" ] && [ ! -e "${'$'}D/closed" ] || { echo "the safety helper is gone"; exit 1; }
            setprop "${'$'}PROP" %MODE%
            [ -e "${'$'}D/closed" ] && { setprop "${'$'}PROP" ""; echo "too late"; exit 1; }
            setprop ctl.restart "${'$'}SVC"
            [ "${'$'}(getprop "${'$'}PROP")" = %MODE% ] && echo "forced %MODE%"
        """.trimIndent()

        val REPORT = """
            getprop -Z ${ForcedMode.PROPERTY} > "${'$'}J/property.txt" 2>&1
            logcat -d -v threadtime -t 20000 2>/dev/null | grep -E 'CamX|CHIUSECASE|camera\.provider|CameraProvider|F DEBUG|F libc' | tail -n 3000 > "${'$'}J/camera-log.txt"
            for f in ${'$'}(ls -t /data/tombstones 2>/dev/null | grep -v '\.pb${'$'}' | head -6); do
              head -c 20000 "/data/tombstones/${'$'}f" 2>/dev/null | grep -q 'camera\.provider' && head -n 400 "/data/tombstones/${'$'}f" > "${'$'}J/${'$'}f.txt"
            done
            chown -R ${'$'}UID_:${'$'}UID_ "${'$'}J"; chmod -R u+rwX "${'$'}J"
        """.trimIndent()
    }
}
