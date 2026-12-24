// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Root lab, tier 1: a read-only scan of what the camera hardware can do versus
 * what the HAL exposes. One su script copies (never writes outside our folder):
 * camera props, `dumpsys media.camera`, the bound sensor names from sysfs, the
 * kernel modules that hold sensor mode tables, camxoverridesettings.txt and camera
 * HAL lib hashes. MediaTek modes come from the kernel driver ([MtkImgsensorElf]);
 * Qualcomm modes from CamX's per-device `SensorModeTable` in the dump.
 * The report lists every sensor mode, flags the ones that look like new lenses
 * (sizes the HAL does not offer, DCG, RAW12/14, high fps) and is saved to
 * Download/RawLens/root-scan/. Nothing is set, forced or patched here.
 */
internal object RootSensorScan {
    class Inputs(val drivers: List<MtkImgsensorElf.Driver>, val bound: Map<String, String>,
        val dump: CameraDumpParser.Dump?, val publicIds: Set<String>, val props: List<String>,
        val hashes: List<String>, val qcomModules: List<String>, val header: String, val errors: List<String>,
        val camxOverrides: List<String> = emptyList(),
        /** Copied `*sensormodule*.bin` files: name to bytes (layout not documented, see [sizeHits]). */
        val qcomBins: List<Pair<String, ByteArray>> = emptyList(),
        /** Session types the phone's own camera log names, with the sensor mode each one ran. */
        val sessions: List<SeenSession> = emptyList()) {
        /** Sensor module files whose mode list could be read. */
        val qcomSensors: List<Pair<String, QcomSensorModule.Module>> by lazy {
            qcomBins.mapNotNull { (n, b) -> QcomSensorModule.parse(b)?.let { n to it } }
        }
        /** The module fitted on [d]: its modes are the HAL's table, row by row. */
        fun qcomSensor(d: CameraDumpParser.Device): QcomSensorModule.Module? = qcomSensors.map { it.second }.firstOrNull { m ->
            d.sensorModes.isNotEmpty() && m.modes.map { it.size } == d.sensorModes.map { it.size }
        }
        fun withDump(d: CameraDumpParser.Dump?) = Inputs(drivers, bound, d, publicIds, props, hashes, qcomModules,
            header, errors, camxOverrides, qcomBins, sessions)
    }
    /** [type] ran sensor mode [mode] on [cameraId] before, in whatever app. */
    data class SeenSession(val cameraId: String, val type: Int, val mode: Int)

    /** Pure: Xiaomi's camera software notes each session ("operation_mode:37379,...,logicalCameraId:0") and the mode it ran. */
    fun seenSessions(log: String): List<SeenSession> {
        var session: MatchResult? = null
        return log.lineSequence().mapNotNull { l ->
            SESSION_LINE.find(l)?.let { session = it; return@mapNotNull null }
            val mode = SESSION_MODE.find(l)?.groupValues?.get(1)?.toIntOrNull()?.takeIf { it >= 0 } ?: return@mapNotNull null
            val (type, camera) = session?.destructured ?: return@mapNotNull null
            type.toIntOrNull()?.takeIf { it != 0 }?.let { SeenSession(camera, it, mode) }
        }.distinct().toList()
    }
    private val SESSION_LINE = Regex("""operation_mode:(\d+),.*logicalCameraId:(\d+)""")
    private val SESSION_MODE = Regex("""currentSensorMode, (-?\d+)""")
    /**
     * One way to ask the HAL for a mode. [keys] / [operatingMode] become the lens's vendor profile;
     * [probe] = false for routes whose value is not known (they are listed, never tried).
     */
    data class Route(val text: String, val keys: List<VendorKeyEntry> = emptyList(),
                     val operatingMode: Int = 0, val probe: Boolean = true,
                     /** Zoom ratio set once frames run: HALs enter sensor zoom on the step, not from the start. */
                     val zoom: Float = 0f,
                     /** Stream use case of the RAW output, e.g. Android's CROPPED_RAW or a maker's full-size one. */
                     val useCase: Long = 0L,
                     /** The RAW is a photo beside a running preview: many full-size modes stay binned or dark without one. */
                     val beside: Boolean = false,
                     val raw10: Boolean = false,
                     /** Qualcomm picks a mode from the session type only when a video stream is present. */
                     val video: Boolean = false,
                     /** Android's own full-size mode (API 31): the session must be told, not only the request. */
                     val maxRes: Boolean = false,
                     /** The full-size stream repeats, beside a stream that is only configured (Xiaomi ManualSuperHD, rawr X14U). */
                     val live: Boolean = false,
                     /** Asked while vivo's own-camera permission is held, see [VivoCameraGate]. */
                     val vivoGate: Boolean = false,
                     /** RAW size to ask for when it is not the mode's own: the rows the mode does not fill stay empty. */
                     val size: MtkImgsensorElf.Size? = null)
    /**
     * [source] = MTK driver name or "HAL id N" (Qualcomm); [index] = force-mode value.
     * [noRoot] / [root] = switches found on this phone that may reach the mode; empty = none known.
     * No-root routes only ask the HAL: whether it obeys is per firmware (many refuse without root).
     * [cameraIds] = HAL ids showing this sensor; [size] = the mode's RAW output; [sizeOffered] = a public RAW size.
     */
    data class Candidate(val source: String, val index: Int, val label: String, val why: String,
                         val noRoot: List<Route>, val root: List<String>,
                         val cameraIds: List<String> = emptyList(), val size: MtkImgsensorElf.Size? = null,
                         val fps: Int = 0, val sizeOffered: Boolean = true,
                         /** What is being asked for when neither a mode number nor a new size names it. */
                         val feature: String? = null,
                         /** Several sizes standing for one unknown real one: the first that works ends the search. */
                         val group: String? = null) {
        val modeText: String get() = feature ?: if (index == NO_MODE) "size" else "mode $index"
    }
    private enum class Offer(val tag: String) { PUBLIC("[HAL size]"), VENDOR("[vendor key only]"), NONE("[NOT IN HAL]") }

    /** [Candidate.index] when only a size is known, not the sensor mode behind it. */
    const val NO_MODE = -1
    const val BLIND_WHY = "mode number not listed anywhere"
    /** All low numbers, then the higher ones that rawr's and our lens profiles use (X300 Ultra, 15 Ultra, Find X9 Ultra). */
    internal val BLIND_MODES = (0..25).toList() + listOf(31, 38, 39, 45)
    /** Full-size mode numbers on OPPO (agingtest) and vivo phones, from the same profiles. */
    private val OPPO_FULL_MODES = listOf(0, 5, 8, 13, 25)
    private val OPPO_X7_FULL_MODES = listOf(16, 17, 19, 32, 35)
    private val VIVO_FULL_MODES = listOf(0, 1, 4, 13)
    private val XIAOMI_FULL_MODES = listOf(0, 1, 2, 11)
    /** Full RAW sizes of phones we have profiles or logs for. */
    private val FULL_SIZES = listOf(8192 to 6144, 8160 to 6144, 8160 to 6128, 8160 to 6120, 8000 to 6000, 6528 to 4896, 12000 to 9000,
        16384 to 12288, 16320 to 12288, 16320 to 12256).map { MtkImgsensorElf.Size(it.first, it.second) }
    private const val XIAOMI_FULL_USE_CASE = 0x80103L
    /** 37379: the main camera's DCG modes of a Xiaomi 15 give frames only in this session type; without it they crash. */
    private const val XIAOMI_DCG_SESSION = 0x9203
    private const val SAMSUNG_FULL_USE_CASE = 0x20000L
    const val CROPPED_RAW_USE_CASE = 6L
    private const val SAMSUNG_SHOOTING = "samsung.android.control.shootingMode"
    private const val SAMSUNG_ADAPTIVE = "samsung.android.control.adaptivePixelMode"
    private const val MOTO_CROP = "com.lenovo.moto.in_sensor_crop.enable"
    private const val QCOM_DCG_STATS = "com.qti.stats_control.DCGMode"
    private val VIVO_HIGH_RES = listOf("vivo.control.ai_highresolution", "vivo.control.ultra_highresolution", "vivo.control.is_ProRaw_on",
        "vivo.control.is_pro_mode", "vivo.control.scenery.subfunction", "com.vivo.current_ui_module", "vivo.control.portrait_high_resolution")
    const val QCOM_CURRENT_MODE = "org.codeaurora.qcamera3.sensor_meta_data"
    private const val QCOM_SESSION = "org.codeaurora.qcamera3.sessionParameters"
    private const val OPLUS_MODE = "com.oplus.engineercamera.agingtest.mode.select"
    private const val MTK_FORCE_PROP = "vendor.debug.cameng.force_sensormode"
    private const val MTK_SEAMLESS = "com.mediatek.seamlessfeature"
    private const val MTK_HDR = "com.mediatek.hdrfeature"
    private const val MTK_CAPTURE = "com.mediatek.control.capture"
    private const val TRANSSION_MODE = "com.transsion.remosaiccustomsensormode"
    private const val MTK_ISZ = "com.mediatek.insensorzoomfeature"
    private const val QCOM_ISZ_STATE = "org.quic.camera.inSensorZoom.InSensorZoomState"

    /** Every tag [noRootRoutes] looks for: Camera2 lists only advertised tags, so a scan without root asks for these by name. */
    val ROUTE_TAGS = listOf("$MTK_SEAMLESS.forceSensorMode", "$MTK_CAPTURE.seamless.remosaicenable", "$MTK_CAPTURE.inSensorZoom.mode", TRANSSION_MODE,
        "com.mediatek.control.capture.remosaicenable",
        "$QCOM_CURRENT_MODE.current_mode", "$QCOM_SESSION.EnableIdealRAW", "$QCOM_SESSION.EnableHDRDCGMode", "$QCOM_SESSION.numHDRexposure",
        "$QCOM_SESSION.EnableInsensorZoom", QCOM_ISZ_STATE, "com.xiaomi.sessionparams.enableLofic", "xiaomi.app.module",
        "vcf.parameter.seamlessMode", "vivo.control.enableln2", "$MTK_SEAMLESS.sensorScenario", "$MTK_SEAMLESS.configSensorScenarios",
        "$MTK_SEAMLESS.configCellCropSensorIds", "$MTK_SEAMLESS.configCellFullSensorIds", "$MTK_HDR.hdrMode", "$MTK_HDR.SessionParamhdrMode",
        "$MTK_ISZ.insensorzoomEnableHints", "xiaomi.insensorzoom.disable",
        "org.quic.camera.hdrfeaturemode.HDRFeatureMode", "org.quic.camera.hdrfeaturemode.NumberOfExpFrames",
        "xiaomi.streaming.sensormode", "xiaomi.remosaic.enabled", "xiaomi.quadcfa.enabled", "vivo.control.forceSensorMode",
        "samsung.android.sensor.pixelMode", "samsung.android.sensor.streamType",
        SAMSUNG_SHOOTING, SAMSUNG_ADAPTIVE, MOTO_CROP, QCOM_DCG_STATS,
        OPLUS_MODE, "com.oplus.is.sdk.camera.package", "com.oplus.is.from.extension",
        "com.xiaomi.sessionparams.clientName") + VIVO_HIGH_RES

    private const val TIMEOUT_S = 120L
    private const val EXPORT_DIR = "Download/RawLens/root-scan/"
    /** Camera-side props only (camera HAL, MTK cameng/vhdr, Qualcomm camx); not display HDR or service pids. */
    private val PROP = Regex("""^\[((?!init\.svc)[^]]*(camera|cameng|camx|vhdr|imgsensor|seninf)[^]]*)]: \[(.*)]$""", RegexOption.IGNORE_CASE)
    private val PROP_SWITCH = Regex("force|sensormode|scenario|hdr|dcg|remosaic|bit|seamless|raw|debug|cell|zoom", RegexOption.IGNORE_CASE)

    /** Qualcomm sensor module files bigger than this are not copied (they are normally tens of KB). */
    private const val BIN_MAX = 4 * 1024 * 1024
    /** Files packed into the shared zip: everything but the full getprop list (serials, accounts). */
    private val ZIP_SKIP = setOf("props.txt", "collected", "su.log")

    /** [zipUri] = report + raw files (dump, MTK drivers, Qualcomm sensor modules) for decoding offline. */
    data class Result(val text: String, val reportUri: Uri?, val zipUri: Uri?,
                      val candidates: List<Candidate> = emptyList(), val publicIds: Set<String> = emptySet())

    private fun script(job: File, uid: Int) = """
        J='${job.absolutePath}'
        echo "id: ${'$'}(id)"
        echo "reading system properties"
        getprop > "${'$'}J/props.txt" 2>&1
        echo "dumping media.camera"
        # RawLens's own root modes restart the camera HAL: a dump taken meanwhile lists no camera at all.
        for try in 1 2 3 4 5 6; do
          dumpsys media.camera > "${'$'}J/dumpsys.txt" 2>&1
          grep -q '^== Camera HAL device' "${'$'}J/dumpsys.txt" && break
          echo "camera service lists no camera yet, waiting"
          sleep 2
        done
        uname -a > "${'$'}J/uname.txt" 2>&1
        echo "reading bound sensors from sysfs"
        for d in /sys/class/video4linux/v4l-subdev*; do
          n=${'$'}(cat "${'$'}d/name" 2>/dev/null)
          case "${'$'}n" in sensor*) echo "${'$'}n ${'$'}(head -1 "${'$'}d/device/debug_sensor_mode_ops" 2>/dev/null)";; esac
        done > "${'$'}J/sensors.txt" 2>/dev/null
        echo "searching kernel modules for sensor mode tables"
        mkdir -p "${'$'}J/ko"
        for f in /vendor_dlkm/lib/modules/*.ko /vendor/lib/modules/*.ko /odm/lib/modules/*.ko /system_dlkm/lib/modules/*.ko; do
          [ -f "${'$'}f" ] || continue
          b=${'$'}(basename "${'$'}f")
          [ -e "${'$'}J/ko/${'$'}b" ] && continue
          # Older phones (imgsensor_isp6s.ko) keep every sensor in one file of another layout: kept for reading by hand.
          case "${'$'}b" in imgsensor*) cp "${'$'}f" "${'$'}J/ko/${'$'}b"; continue;; esac
          grep -q mode_struct "${'$'}f" 2>/dev/null && cp "${'$'}f" "${'$'}J/ko/${'$'}b"
        done
        echo "searching Qualcomm sensor modules"
        mkdir -p "${'$'}J/qcom"
        for f in /vendor/lib64/camera/*sensormodule* /odm/lib64/camera/*sensormodule* /vendor/lib/camera/*sensormodule*; do
          [ -f "${'$'}f" ] || continue
          b=${'$'}(basename "${'$'}f")
          echo "${'$'}f"
          [ -e "${'$'}J/qcom/${'$'}b" ] && continue
          [ ${'$'}(stat -c %s "${'$'}f" 2>/dev/null || echo 0) -le $BIN_MAX ] && cp "${'$'}f" "${'$'}J/qcom/${'$'}b"
        done > "${'$'}J/qcom.txt" 2>/dev/null
        for f in /vendor/lib64/camera/com.qti.sensor.* /odm/lib64/camera/com.qti.sensor.*; do
          [ -f "${'$'}f" ] || continue
          b=${'$'}(basename "${'$'}f")
          echo "${'$'}f" >> "${'$'}J/qcom.txt"
          [ -e "${'$'}J/qcom/${'$'}b" ] || { [ ${'$'}(stat -c %s "${'$'}f" 2>/dev/null || echo 0) -le $BIN_MAX ] && cp "${'$'}f" "${'$'}J/qcom/${'$'}b"; }
        done
        for f in /vendor/etc/camera/camxoverridesettings.txt /odm/etc/camera/camxoverridesettings.txt; do
          [ -f "${'$'}f" ] && { echo "# ${'$'}f"; cat "${'$'}f"; }
        done > "${'$'}J/camx.txt" 2>/dev/null
        cat /data/vendor/camera/ipadumpfile/*.txt > "${'$'}J/sessions.txt" 2>/dev/null
        echo "finding camera files on every partition"
        parts=""
        for d in /vendor /odm /product /system_ext /vendor_dlkm /odm_dlkm /my_* /mi_ext /cust /efs /mnt/vendor /data/vendor; do [ -d "${'$'}d" ] && parts="${'$'}parts ${'$'}d"; done
        # Lists first, then one tar per group: a process per file took over a minute.
        find ${'$'}parts -xdev -maxdepth 7 -type f \( -ipath '*camera*' -o -iname '*eeprom*' -o -iname '*otp*' -o -iname '*remosaic*' -o -iname '*imgsensor*' \) 2>/dev/null | grep -viE '\.(jpe?g|png|webp|heic|raw|yuv|dng|log|dump|ttf|otf)$' | sort -u > "${'$'}J/camera-files.txt"
        echo "packing configuration and calibration files"
        find ${'$'}parts -xdev -maxdepth 7 -type f -size -256k \( \( -ipath '*camera*' \( -name '*.xml' -o -name '*.json' -o -name '*.txt' -o -name '*.conf' -o -name '*.cfg' -o -name '*.ini' \) \) -o -iname '*eeprom*' -o -iname '*otp*' -o -iname '*calib*' -o -iname '*dualcam*' -o -iname '*_lsc*' \) 2>/dev/null | grep -vE '\.(so|log)$' | head -2000 > "${'$'}J/pack.txt"
        tar -cf "${'$'}J/camera-config.tar" -T "${'$'}J/pack.txt" 2>/dev/null
        echo "packing camera nodes of the device tree"
        find /proc/device-tree/ -maxdepth 6 -type d \( -iname '*cam*' -o -iname '*imgsensor*' -o -iname '*eeprom*' -o -iname '*actuator*' -o -iname '*ois*' \) 2>/dev/null | grep -v pinctrl > "${'$'}J/pack.txt"
        tar -cf "${'$'}J/device-tree.tar" -T "${'$'}J/pack.txt" 2>/dev/null
        rm -f "${'$'}J/pack.txt"
        echo "reading camera lines of the kernel log"
        (dmesg; logcat -d -b kernel) 2>/dev/null | grep -iE 'camera|imgsensor|sensor_|eeprom|remosaic|seninf|cam_' | tail -4000 > "${'$'}J/kernel-log.txt"
        for f in /proc/driver/camera_info /proc/driver/camera_info_ext /sys/class/camera/rear/rear_sensorid /sys/class/camera/rear/rear_camfw_full; do
          [ -r "${'$'}f" ] && { echo "== ${'$'}f"; cat "${'$'}f"; }
        done > "${'$'}J/kernel-info.txt" 2>/dev/null
        { service list | grep -iE 'cam|isp'; ps -A -o PID,USER,NAME,ARGS | grep -iE 'camera|cameraprovider' | grep -v grep; } > "${'$'}J/services.txt" 2>/dev/null
        echo "hashing camera HAL libraries"
        sha256sum /vendor/lib64/hw/*camera* /vendor/bin/hw/*camera* /vendor/lib64/libmtkcam_metastore* 2>/dev/null > "${'$'}J/hashes.txt"
        chown -R $uid:$uid "${'$'}J"; chmod -R u+rwX "${'$'}J"
        echo done > "${'$'}J/collected"
    """.trimIndent()

    /** Blocking: runs the su script, which fills [job] for [collect]. [onLine] gets its step messages. */
    @Throws(IOException::class)
    fun collectWithRoot(job: File, onLine: (String) -> Unit = {}) {
        val log = File(job, "su.log")
        val p = ProcessBuilder("su", "-c", script(job, android.os.Process.myUid())).redirectErrorStream(true).start()
        // On its own thread: a script that hangs without printing must still hit the timeout.
        val reader = Thread({
            runCatching {
                log.bufferedWriter().use { out ->
                    p.inputStream.bufferedReader().forEachLine { out.appendLine(it); out.flush(); onLine(it) }
                }
            }
        }, "root-scan-log").apply { start() }
        if (!p.waitFor(TIMEOUT_S, TimeUnit.SECONDS)) { p.destroy(); throw IOException("root scan timed out") }
        reader.join(1000)
        if (!File(job, "collected").exists()) throw IOException("su refused or failed: " + log.readTextOrEmpty().takeLast(500))
    }

    /** Blocking: run off the main thread. Returns the report text and its exported Uri. */
    @Throws(IOException::class)
    fun run(context: Context): Result {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(context.noBackupFilesDir, "root-scan/$stamp").apply { if (!mkdirs()) throw IOException("mkdir $this") }
        collectWithRoot(job)
        val publicIds = runCatching {
            (context.getSystemService(Context.CAMERA_SERVICE) as CameraManager).cameraIdList.toSet()
        }.getOrDefault(emptySet())
        val header = "RawLens root sensor scan $stamp\n" +
            "model=${Build.MANUFACTURER} ${Build.MODEL} device=${Build.DEVICE} sdk=${Build.VERSION.SDK_INT}\n" +
            "soc=${if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE}\n" +
            "fingerprint=${Build.FINGERPRINT}\nkernel=${File(job, "uname.txt").readTextOrEmpty().trim()}\n"
        val inputs = collect(job, publicIds, header)
        val text = report(inputs)
        File(job, "report.txt").writeText(text)
        val uri = runCatching { export(context, "root-scan-$stamp.txt", "text/plain") { it.write(text.toByteArray()) } }.getOrNull()
        val zip = runCatching { export(context, "root-scan-$stamp.zip", "application/zip") { zipJob(job, it) } }.getOrNull()
        return Result(text, uri, zip, candidates(inputs), publicIds)
    }

    /** Every collected file but the ones in [ZIP_SKIP]. */
    internal fun zipJob(job: File, out: java.io.OutputStream) {
        java.util.zip.ZipOutputStream(out).use { z ->
            job.walkTopDown().filter { it.isFile && it.name !in ZIP_SKIP }.forEach { f ->
                z.putNextEntry(java.util.zip.ZipEntry(f.relativeTo(job).path)); f.inputStream().use { it.copyTo(z) }; z.closeEntry()
            }
        }
    }

    /** Reads a collected job folder (also used by the JVM test on files pulled from a phone). */
    fun collect(job: File, publicIds: Set<String>, header: String): Inputs {
        val errors = ArrayList<String>()
        val drivers = File(job, "ko").listFiles().orEmpty().sortedBy { it.name }.flatMap { f ->
            runCatching { MtkImgsensorElf.parse(f.readBytes(), f.name) }
                .onFailure { errors += "${f.name}: ${it.message}" }.getOrDefault(emptyList())
        }
        val bound = File(job, "sensors.txt").readTextOrEmpty().lines().mapNotNull { l ->
            Regex("""^(sensor\d+)\s+\((\S+)\)""").find(l)?.let { it.groupValues[2] to it.groupValues[1] }
        }.toMap()
        val dump = File(job, "dumpsys.txt").takeIf(File::isFile)?.let { runCatching { CameraDumpParser.parse(it.readText()) }
            .onFailure { e -> errors += "dumpsys: ${e.message}" }.getOrNull() }
        val props = File(job, "props.txt").readTextOrEmpty().lines().mapNotNull { PROP.find(it) }
            .filter { PROP_SWITCH.containsMatchIn(it.groupValues[1]) }.map { "${it.groupValues[1]} = ${it.groupValues[3]}" }
        return Inputs(drivers, bound, dump, publicIds, props, File(job, "hashes.txt").readTextOrEmpty().lines().filter(String::isNotBlank),
            File(job, "qcom.txt").readTextOrEmpty().lines().filter(String::isNotBlank), header, errors,
            File(job, "camx.txt").readTextOrEmpty().lines().map(String::trim).filter { it.isNotEmpty() && !it.startsWith("//") && !it.startsWith(";") },
            File(job, "qcom").listFiles().orEmpty().filter(File::isFile).sortedBy { it.name }.map { it.name to it.readBytes() },
            seenSessions(File(job, "sessions.txt").readTextOrEmpty()))
    }

    fun candidates(i: Inputs): List<Candidate> {
        val mtk = i.drivers.filter { i.bound.isEmpty() || it.name in i.bound }.flatMap { d ->
            val devices = matchDevices(i, d)
            val largest = d.modes.mapNotNull { it.image }.maxOfOrNull { it.width.toLong() * it.height } ?: 0L
            d.modes.mapNotNull { m ->
                val img = m.image ?: return@mapNotNull null
                why(m, devices)?.let {
                    val size = MtkImgsensorElf.Size(img.width, img.height)
                    val full = img.width.toLong() * img.height == largest && largest > 20_000_000L
                    val vendorKey = devices.firstNotNullOfOrNull { dev -> dev.vendorRawSizes[size] }
                    val o = offer(devices, size)
                    Candidate(d.name, m.index, m.scenario, it,
                        noRootRoutes(i, m.index, size, o, vendorKey, full, mtk = true),
                        buildList {
                            if (i.props.any { p -> p.startsWith(MTK_FORCE_PROP) })
                                add("setprop $MTK_FORCE_PROP ${m.index} + restart camerahalserver")
                        },
                        devices.map { dev -> dev.id }, size, m.timing?.maxFps?.toInt() ?: 0, o == Offer.PUBLIC)
                }
            }
        }
        val qcom = i.dump?.devices.orEmpty().flatMap { d ->
            val largest = d.sensorModes.maxOfOrNull { it.size.width.toLong() * it.size.height } ?: 0L
            val sensor = i.qcomSensor(d)
            d.sensorModes.mapNotNull { m ->
                val r = ArrayList<String>()
                val s = sensor?.modes?.get(m.index)
                val o = offer(listOf(d), m.size)
                when (o) {
                    Offer.NONE -> r += "size not offered by HAL"
                    Offer.VENDOR -> r += "size only in vendor key ${d.vendorRawSizes[m.size]?.substringAfterLast('.')}"
                    Offer.PUBLIC, null -> {}
                }
                if (m.fps >= 60) r += "${m.fps} fps"
                // The table shows a DCG, zoom-crop or low-noise mode as one more row of the normal size.
                val twin = d.sensorModes.firstOrNull { it.index < m.index && it.size == m.size && it.fps == m.fps }
                if (s != null) {
                    if (s.bits >= 12) r += "RAW${s.bits} on the wire"
                    if (s.exposures > 1) r += "${s.exposures} picture streams (split DCG or multi-exposure)"
                    if (twin != null && s.binning < sensor.modes[twin.index].binning) r += "centre crop (zoom)"
                }
                if (twin != null && r.isEmpty()) r += "same size and speed as mode ${twin.index}: maybe DCG, DSG, zoom crop or low noise"
                if (r.isEmpty()) return@mapNotNull null
                val full = m.size.width.toLong() * m.size.height == largest && largest > 20_000_000L
                Candidate("HAL id ${d.id}", m.index, "${m.size}@${m.fps}", r.joinToString(", "),
                    noRootRoutes(i, m.index, m.size, o, d.vendorRawSizes[m.size], full, mtk = false,
                        dcg = if (s != null) s.bits >= 12 || s.exposures > 1 else twin != null,
                        // The log names the camera that was opened; its lens can have an id of its own with the same table.
                        seen = i.sessions.filter { x -> x.mode == m.index && i.dump?.devices?.firstOrNull { it.id == x.cameraId }?.sensorModes == d.sensorModes }
                            .map { it.type }.distinct(),
                        normal = d.rawSizes.maxByOrNull { it.width.toLong() * it.height }),
                    listOf("setprop vendor.debug.camera.overrideForceSensorMode ${m.index} + restart the camera provider",
                        "camxoverridesettings overrideForceSensorMode=${m.index}" +
                        if (full) " exposeFullSizeForQCFA=TRUE useFeatureForQCFA=0" else ""),
                    listOf(d.id), m.size, m.fps, o == Offer.PUBLIC)
            }
        }
        // Phones whose mode tables cannot be read: MediaTek without root, Exynos, Tensor.
        val known = (mtk + qcom).flatMap { it.cameraIds }.toSet()
        return mtk + qcom + i.dump?.devices.orEmpty().filter { it.id !in known && it.sensorModes.isEmpty() }.flatMap { d ->
            sizeCandidates(i, d).ifEmpty { guessedSizes(i, d) }
        }
    }

    /** No list on the phone names a full size: try the known ones that are 2, 3 or 4 times the normal RAW. */
    private fun guessedSizes(i: Inputs, d: CameraDumpParser.Device): List<Candidate> {
        val normal = d.rawSizes.maxByOrNull { it.width.toLong() * it.height } ?: return emptyList()
        if (i.drivers.isNotEmpty()) return emptyList()
        fun fits(full: Int, part: Int, k: Int) = kotlin.math.abs(full - part * k) <= full / 100
        return listOf(2, 3, 4).flatMap { k ->
            FULL_SIZES.filter { fits(it.width, normal.width, k) && fits(it.height, normal.height, k) }.map { size ->
                Candidate("HAL id ${d.id}", NO_MODE, "$size", "size guessed: ${k}x the normal one",
                    noRootRoutes(i, null, size, Offer.NONE, null, full = true, mtk = mediatek(i)), emptyList(), listOf(d.id), size,
                    sizeOffered = false, group = "full${k}x")
            }
        }
    }

    /**
     * Phones that take a mode number but do not say which numbers exist (MediaTek without root): one candidate
     * per number at the normal RAW size. Only the probe can tell whether a number does anything.
     */
    fun blindCandidates(i: Inputs, cameraIds: Set<String>): List<Candidate> {
        if (i.drivers.isNotEmpty()) return emptyList()
        val mtk = mediatek(i)
        // OPPO numbers these modes its own way, so a mode table says nothing about them.
        val own = OPLUS_MODE in i.dump?.vendorTags.orEmpty()
        return i.dump?.devices.orEmpty().filter { it.id in cameraIds && (it.sensorModes.isEmpty() || own) }.flatMap { d ->
            val size = d.rawSizes.maxByOrNull { it.width.toLong() * it.height } ?: return@flatMap emptyList()
            BLIND_MODES.mapNotNull { n ->
                // The second route is Xiaomi's DCG form of the same number; it is skipped when the plain one works.
                val routes = noRootRoutes(i, n, size, Offer.PUBLIC, null, full = false, mtk = mtk, dcg = true).filter { it.probe && !it.video }.take(2)
                if (routes.isEmpty()) return@mapNotNull null
                Candidate("HAL id ${d.id}", n, "number tried blindly", BLIND_WHY, routes, emptyList(), listOf(d.id), size)
            }
        }
    }

    /**
     * Sensor features asked for by their own key instead of a mode number: DCG, LOFIC, low noise and in-sensor
     * zoom (ISZ). DSG has no key in any phone seen so far: it is one of the numbered modes. The size stays the normal one, so
     * the picture or its bit depth has to prove them. Values come from the camera's own lists where it has one.
     */
    fun featureCandidates(i: Inputs): List<Candidate> = i.dump?.devices.orEmpty().flatMap { d ->
        val tags = i.dump?.vendorTags.orEmpty()
        val size = d.rawSizes.maxByOrNull { it.width.toLong() * it.height } ?: return@flatMap emptyList()
        fun has(tag: String) = tag in tags
        fun ints(name: String, value: Int, type: VendorKeyType = VendorKeyType.INT) =
            listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map { VendorKeyEntry(name, type, it, "$value") }
        fun option(name: String) = d.options[name].orEmpty().filter { it != 0 }.distinct()
        val out = ArrayList<Candidate>()
        fun add(feature: String, vararg routes: Route) {
            out += Candidate("HAL id ${d.id}", NO_MODE, "vendor key", "$feature by vendor key", routes.toList(), emptyList(),
                listOf(d.id), size, feature = feature)
        }

        val dcg = "$QCOM_SESSION.EnableHDRDCGMode"; val exposures = "$QCOM_SESSION.numHDRexposure"; val lofic = "com.xiaomi.sessionparams.enableLofic"
        if (has(dcg)) for (word in option(CameraDumpParser.QCOM_DCG_MODES)) {
            // Packed as mode, bits, bits of the second stream; mode 5 sends two streams.
            val n = if (word and 0xff == 5) 2 else 1
            val off = if (has(lofic)) ints(lofic, 0) else emptyList()
            val count = if (has(exposures)) ints(exposures, n) else emptyList()
            // The first form kills the camera service of a Motorola Signature when RAW is the only stream.
            add("DCG ${word shr 8 and 0xff}-bit",
                Route("EnableHDRDCGMode $word (from HDRDCGModes) + numHDRexposure $n beside a preview", ints(dcg, word) + count + off, beside = true),
                Route("EnableHDRDCGMode $word", ints(dcg, word) + off),
                Route("EnableHDRDCGMode ${word and 0xff}", ints(dcg, word and 0xff) + off),
                Route("EnableHDRDCGMode $word + numHDRexposure $n", ints(dcg, word) + count + off))
        }
        if (has(QCOM_DCG_STATS)) add("DCG", Route("request $QCOM_DCG_STATS 1", ints(QCOM_DCG_STATS, 1).drop(1)))
        if (has(MOTO_CROP)) add("ISZ 2x", Route("$MOTO_CROP 1, zoom 2x", ints(MOTO_CROP, 1), zoom = 2f))
        if (has(lofic)) add("LOFIC", Route("session $lofic 1", ints(lofic, 1)))
        val module = if (has("xiaomi.app.module")) ints("xiaomi.app.module", 163) else emptyList()
        for (key in listOf("$QCOM_SESSION.EnableInsensorZoom", QCOM_ISZ_STATE).filter(::has)) {
            if (module.isNotEmpty()) add("ISZ 2x", Route("session type 0x9005 + $key 1 + xiaomi.app.module 163, zoom 2x",
                ints(key, 1) + module, operatingMode = 0x9005, zoom = 2f))
            add("ISZ 2x", Route("$key 1, zoom 2x", ints(key, 1), zoom = 2f))
        }
        if (has("vcf.parameter.seamlessMode")) for ((n, what) in listOf(3 to "ISZ 2x", 769 to "ISZ 4x", 13 to "low noise"))
            add(what, Route("vcf.parameter.seamlessMode $n (vivo)", ints("vcf.parameter.seamlessMode", n)))
        if (has("vivo.control.enableln2")) add("low noise", Route("vivo.control.enableln2 1", ints("vivo.control.enableln2", 1)))

        if (has("$MTK_ISZ.insensorzoomEnableHints") && d.options["$MTK_ISZ.insensorzoomSupportPhysicalIds"] != null)
            add("ISZ 2x", Route("$MTK_ISZ.insensorzoomEnableHints 1 (value guessed), zoom 2x", ints("$MTK_ISZ.insensorzoomEnableHints", 1) +
                if (has("xiaomi.insensorzoom.disable")) ints("xiaomi.insensorzoom.disable", 0) else emptyList(), zoom = 2f))
        // Helio G99 (TECNO KL7): a 3x3 sensor crops at 3x, a 2x2 one at 2x. What the keys take is guessed.
        for (zoom in listOf(2, 3)) for (key in listOf("$MTK_CAPTURE.inSensorZoom.mode", "$MTK_CAPTURE.seamless.remosaicenable").filter(::has))
            add("ISZ ${zoom}x", Route("$key 1 (value guessed), zoom ${zoom}x", ints(key, 1).drop(1), zoom = zoom.toFloat()))
        for ((ids, config, what) in listOf(Triple("availableCellCropSensorIds", "configCellCropSensorIds", "ISZ cell crop"),
            Triple("availableCellFullSensorIds", "configCellFullSensorIds", "cell full")))
            if (has("$MTK_SEAMLESS.$config")) d.options["$MTK_SEAMLESS.$ids"].orEmpty().distinct().forEach { id ->
                add(what, Route("$MTK_SEAMLESS.$config [$id], zoom 2x", ints("$MTK_SEAMLESS.$config", id, VendorKeyType.INT_ARRAY), zoom = 2f)) }
        if (has("$MTK_SEAMLESS.sensorScenario")) for (n in option("$MTK_SEAMLESS.availableSensorScenarios"))
            add("scenario $n", Route("$MTK_SEAMLESS.sensorScenario [0,$n]", listOf(
                VendorKeyEntry("$MTK_SEAMLESS.sensorScenario", VendorKeyType.INT_ARRAY, VendorKeyScope.SESSION, "0,$n"),
                VendorKeyEntry("$MTK_SEAMLESS.sensorScenario", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "0,$n"))))
        if (has("$MTK_HDR.hdrMode") && has("$MTK_HDR.SessionParamhdrMode"))
            for (n in (option("$MTK_HDR.availableVhdrModes") + option("$MTK_HDR.availableStaggerHdrModes")).distinct())
                add("sensor HDR $n", Route("$MTK_HDR.SessionParamhdrMode + hdrMode $n",
                    ints("$MTK_HDR.SessionParamhdrMode", n) + ints("$MTK_HDR.hdrMode", n)))

        // No vendor key at all: some HALs switch the sensor on an ordinary zoom, and Android 14 has an official way.
        add("ISZ 2x", Route("plain zoom 2x", zoom = 2f), Route("Android CROPPED_RAW stream, zoom 2x", zoom = 2f, useCase = CROPPED_RAW_USE_CASE))
        out
    }

    /** Older MediaTek phones (Helio G99) have the remosaic keys but no forceSensorMode. */
    private fun mediatek(i: Inputs) = i.dump?.vendorTags.orEmpty().any { it.startsWith("com.mediatek.") }

    /** RAW sizes [d] lists only in its maximum-resolution map or a vendor key; the sensor mode is not known. */
    private fun sizeCandidates(i: Inputs, d: CameraDumpParser.Device): List<Candidate> {
        val extra = (d.maxResRawSizes + d.vendorRawSizes.keys)
            .filter { it !in d.rawSizes && it.width.toLong() * it.height >= 1_000_000L }
        val largest = extra.maxOfOrNull { it.width.toLong() * it.height } ?: return emptyList()
        return extra.map { size ->
            val pixels = size.width.toLong() * size.height
            val vendorKey = d.vendorRawSizes[size]
            val maxRes = size in d.maxResRawSizes
            Candidate("HAL id ${d.id}", NO_MODE, "$size",
                if (maxRes) "size only in the maximum-resolution map" else "size only in vendor key ${vendorKey?.substringAfterLast('.')}",
                (if (maxRes) listOf(Route("RAW $size + android.sensor.pixelMode 1 (maximum resolution)",
                    listOf(VendorKeyEntry("android.sensor.pixelMode", VendorKeyType.INT, VendorKeyScope.REQUEST, "1")), maxRes = true)) else emptyList()) +
                    noRootRoutes(i, null, size, if (vendorKey != null) Offer.VENDOR else null, vendorKey,
                        pixels == largest && largest > 20_000_000L, mtk = mediatek(i)),
                emptyList(), listOf(d.id), size, 0, sizeOffered = false)
        }
    }

    /**
     * Request/session routes that ordinary apps use (PhotonCamera, SCAMERA, rawr), listed only when this
     * phone defines the tag. [n] = null: the mode is not known, so routes that name one are left out. Sources: PhotonCamera VendorTagUtils + getAllTargets, our vendor profiles.
     */
    private fun noRootRoutes(i: Inputs, n: Int?, size: MtkImgsensorElf.Size, offer: Offer?, vendorKey: String?,
                             full: Boolean, mtk: Boolean, dcg: Boolean = false,
                             /** Session types this mode ran in before, see [seenSessions]. */ seen: List<Int> = emptyList(),
                             normal: MtkImgsensorElf.Size? = null): List<Route> {
        val t = i.dump?.vendorTags.orEmpty()
        fun has(tag: String) = tag in t
        fun key(name: String, type: VendorKeyType, value: String, scope: VendorKeyScope = VendorKeyScope.REQUEST) =
            VendorKeyEntry(name, type, scope, value)
        fun both(name: String, type: VendorKeyType, value: String) =
            listOf(key(name, type, value, VendorKeyScope.SESSION), key(name, type, value))
        val routes = buildList {
            when (offer) {
                Offer.VENDOR -> add(Route("RAW $size from vendor key ${vendorKey ?: "?"} + reader usage 0x100000"))
                Offer.NONE -> if (full) {
                    add(Route("RAW $size + reader usage 0x100000 (HAL may refuse an unlisted size)"))
                    add(Route("RAW $size + reader usage 0x100000 beside a preview", beside = true))
                }
                else -> {}
            }
            if (mtk) {
                if (n != null && has("$MTK_SEAMLESS.forceSensorMode")) add(Route("request $MTK_SEAMLESS.forceSensorMode [0,$n]",
                    both("$MTK_SEAMLESS.forceSensorMode", VendorKeyType.INT_ARRAY, "0,$n")))
                if (n != null && has(TRANSSION_MODE)) add(Route("request $TRANSSION_MODE [$n] (TECNO, Infinix)",
                    listOf(key(TRANSSION_MODE, VendorKeyType.INT, "$n"))))
                if (full && has("com.mediatek.control.capture.remosaicenable")) add(Route("request com.mediatek.control.capture.remosaicenable [1]",
                    listOf(key("com.mediatek.control.capture.remosaicenable", VendorKeyType.INT_ARRAY, "1"))))
            } else {
                // Only 4 bits of the session type carry the mode.
                if (n != null && n < 15 && i.dump?.devices.orEmpty().any { it.sensorModes.isNotEmpty() }) add(Route(
                    "session type 0x%x beside a video stream".format((n + 1) shl 16), operatingMode = (n + 1) shl 16, video = true))
                if (n != null && has("$QCOM_CURRENT_MODE.current_mode")) add(Route("request $QCOM_CURRENT_MODE.current_mode [$n]",
                    both("$QCOM_CURRENT_MODE.current_mode", VendorKeyType.INT, "$n")))
                val ideal = QCOM_SESSION
                val mode = if (n != null && has("$QCOM_CURRENT_MODE.current_mode"))
                    both("$QCOM_CURRENT_MODE.current_mode", VendorKeyType.INT, "$n") else emptyList()
                fun inSession(type: Int, from: String) {
                    val text = "session type 0x%x + current_mode [$n] ($from)".format(type)
                    add(Route(text, mode, operatingMode = type))
                    // rawr takes this mode in the normal size, with empty rows at the end.
                    if (normal != null && normal.width == size.width && normal.height > size.height)
                        add(Route("$text in RAW $normal", mode, operatingMode = type, size = normal))
                }
                // Proven on this very phone: sorted before the plain key, which can take the camera service down.
                if (mode.isNotEmpty()) seen.forEach { inSession(it, "seen in the phone's own log") }
                val hdr = "org.quic.camera.hdrfeaturemode"
                if (dcg && mode.isNotEmpty() && has("$hdr.HDRFeatureMode") && has("$hdr.NumberOfExpFrames"))
                    add(Route("request HDRFeatureMode 1 + NumberOfExpFrames 2 + current_mode [$n] (Xiaomi 15 Ultra DCG)",
                        listOf(key("$hdr.HDRFeatureMode", VendorKeyType.INT, "1"), key("$hdr.NumberOfExpFrames", VendorKeyType.INT, "2")) + mode))
                if (dcg && mode.isNotEmpty() && XIAOMI_DCG_SESSION !in seen && t.any { it.startsWith("xiaomi.") || it.startsWith("com.xiaomi.") })
                    inSession(XIAOMI_DCG_SESSION, "Xiaomi 15 DCG")
                if (full && has("$ideal.EnableIdealRAW")) add(Route(
                    "session type 32777 + sessionParameters EnableIdealRAW/EnableXCFAOptimization 1, RawCbSourceType 1 (OnePlus Quad Res)",
                    listOf(key("$ideal.EnableIdealRAW", VendorKeyType.BYTE, "1"), key("$ideal.EnableXCFAOptimization", VendorKeyType.BYTE, "1"),
                        key("$ideal.RawCbSourceType", VendorKeyType.INT, "1")), operatingMode = 32777))
            }
            if (n != null && has("xiaomi.streaming.sensormode")) add(Route("request xiaomi.streaming.sensormode [$n] (untested)",
                listOf(key("xiaomi.streaming.sensormode", VendorKeyType.INT, "$n"))))
            if (full && has("xiaomi.remosaic.enabled")) add(Route("still request xiaomi.remosaic.enabled 1" +
                if (has("xiaomi.quadcfa.enabled")) " + xiaomi.quadcfa.enabled 1" else "",
                listOf(key("xiaomi.remosaic.enabled", VendorKeyType.BYTE, "1")) +
                    if (has("xiaomi.quadcfa.enabled")) listOf(key("xiaomi.quadcfa.enabled", VendorKeyType.BYTE, "1")) else emptyList()))
            if (full && has("xiaomi.remosaic.enabled")) add(Route("session type 0x9004 + still xiaomi.remosaic.enabled 1 (Xiaomi 17 Ultra 200 MP)",
                listOf(key("xiaomi.remosaic.enabled", VendorKeyType.BYTE, "1")), operatingMode = 0x9004))
            // Tried even when a single photo worked: a repeating stream is what bursts need.
            if (full && has("xiaomi.remosaic.enabled")) add(Route(
                "live: session type 0x9007 + use case 0x10004 + xiaomi.remosaic.enabled 1 (Xiaomi 14 Ultra 5x)",
                both("xiaomi.remosaic.enabled", VendorKeyType.BYTE, "1"), operatingMode = 0x9007, useCase = 0x10004L, live = true))
            // rawr's Xiaomi photo lenses: the maker's stream use case, and mode + remosaic on the photo alone.
            val xiaomi = t.any { it.startsWith("xiaomi.") || it.startsWith("com.xiaomi.") }
            if (full && xiaomi && has("$QCOM_CURRENT_MODE.current_mode")) for (m in n?.let(::listOf) ?: XIAOMI_FULL_MODES) {
                val mode = key("$QCOM_CURRENT_MODE.current_mode", VendorKeyType.INT, "$m")
                val remosaic = key("xiaomi.remosaic.enabled", VendorKeyType.BYTE, "1").takeIf { has(it.name) }
                if (remosaic != null) add(Route("photo: use case 0x80103 + current_mode [$m] + remosaic (Xiaomi 17 Ultra)", listOf(mode, remosaic),
                    useCase = XIAOMI_FULL_USE_CASE, beside = true))
                add(Route("photo: use case 0x80103 + current_mode [$m] (Xiaomi 15/17 Ultra)", listOf(mode), useCase = XIAOMI_FULL_USE_CASE, beside = true))
                add(Route("photo: current_mode [$m] (Xiaomi 15)", listOf(mode), beside = true))
                if (size.width > 12000) add(Route("photo: RAW10 + session type 0x9004 + use case 0x80103 + current_mode [$m] (Xiaomi 15 Ultra 200 MP)",
                    listOf(mode), operatingMode = 0x9004, useCase = XIAOMI_FULL_USE_CASE, beside = true, raw10 = true))
            }
            if (full && xiaomi && size.width > 12000) for (on in listOf(true, false)) add(Route(
                "photo: RAW10 + session type 0x9004 + use case 0x80103" + (if (on) " + remosaic (Xiaomi 200 MP)" else " (Xiaomi 200 MP, raw pixels)"),
                if (on && has("xiaomi.remosaic.enabled")) listOf(key("xiaomi.remosaic.enabled", VendorKeyType.BYTE, "1")) else emptyList(),
                operatingMode = 0x9004, useCase = XIAOMI_FULL_USE_CASE, beside = true, raw10 = true))
            if (full && has(SAMSUNG_SHOOTING)) add(Route("photo: shootingMode 39 + adaptivePixelMode 0 + use case 0x20000 (Galaxy 50 MP)",
                both(SAMSUNG_SHOOTING, VendorKeyType.INT, "39") + both(SAMSUNG_ADAPTIVE, VendorKeyType.INT, "0"),
                useCase = SAMSUNG_FULL_USE_CASE, beside = true))
            if (full && has("vivo.control.forceSensorMode")) for (m in n?.let(::listOf) ?: VIVO_FULL_MODES)
                add(Route("photo: vivo.control.forceSensorMode [$m] (X200 Ultra, S50)",
                    (if (has("vivo.control.portrait_high_resolution")) both("vivo.control.portrait_high_resolution", VendorKeyType.BYTE, "1") else emptyList()) +
                        key("vivo.control.forceSensorMode", VendorKeyType.INT, "$m"), beside = true))
            val vivoSize = if (size.width > 10000) "vivo.control.ultra_highresolution" else "vivo.control.ai_highresolution"
            if (full && has(vivoSize)) add(Route("photo: $vivoSize 1 + ProRaw keys (X300 Ultra)",
                listOf(vivoSize to 1, "vivo.control.is_ProRaw_on" to 2, "vivo.control.is_pro_mode" to 1, "vivo.control.scenery.subfunction" to 5)
                    .flatMap { (k, v) -> both(k, VendorKeyType.INT, "$v") } + key("com.vivo.current_ui_module", VendorKeyType.INT, "74"), beside = true))
            if (full && has("vivo.control.forceSensorMode"))
                add(Route("vivo full size may also need vivo's own-camera permission (VivoCameraManager key 40 = 1): RawLens Probe retries with it, RawLens holds it for photo lenses", probe = false))
            if (n != null && has("vivo.control.forceSensorMode")) add(Route("vivo.control.forceSensorMode [$n]",
                both("vivo.control.forceSensorMode", VendorKeyType.INT, "$n")))
            if (full && has("samsung.android.sensor.pixelMode")) add(Route("samsung.android.sensor.pixelMode 0 + streamType 0 (full)",
                both("samsung.android.sensor.pixelMode", VendorKeyType.BYTE, "0") +
                    if (has("samsung.android.sensor.streamType")) listOf(key("samsung.android.sensor.streamType", VendorKeyType.INT, "0")) else emptyList()))
            // INT also fills a byte tag; a BYTE value is refused where the tag is an int (Find X9 Ultra).
            val sdk = listOfNotNull(
                key("com.oplus.is.sdk.camera.package", VendorKeyType.BYTE, "1", VendorKeyScope.SESSION).takeIf { has(it.name) },
                key("com.oplus.is.from.extension", VendorKeyType.INT, "1", VendorKeyScope.SESSION).takeIf { has(it.name) })
            if (full && sdk.isNotEmpty()) add(Route("photo: RAW10 + OPLUS SDK camera keys (Find X9 Ultra 200 MP)", sdk, beside = true, raw10 = true))
            if (has(OPLUS_MODE)) {
                if (n != null) add(Route("$OPLUS_MODE [$n] with the OPLUS SDK camera keys", both(OPLUS_MODE, VendorKeyType.INT, "$n") + sdk))
                // realme 14 and 15 Pro check who sends the SDK keys and refuse other apps.
                if (n != null && sdk.isNotEmpty()) add(Route("$OPLUS_MODE [$n]", both(OPLUS_MODE, VendorKeyType.INT, "$n")))
                if (full) for (m in OPPO_FULL_MODES)
                    add(Route("photo: RAW10 + $OPLUS_MODE [$m] (Find X9 Ultra)", sdk + key(OPLUS_MODE, VendorKeyType.INT, "$m"), beside = true, raw10 = true))
                if (full) for (m in OPPO_X7_FULL_MODES) {
                    add(Route("photo: $OPLUS_MODE [$m] (Find X8 Ultra)", sdk + key(OPLUS_MODE, VendorKeyType.INT, "$m"), beside = true))
                    add(Route("photo: session type 0x9002 + $OPLUS_MODE [$m] (Find X7/X8 Ultra)", both(OPLUS_MODE, VendorKeyType.INT, "$m"),
                        operatingMode = 0x9002, beside = true))
                    add(Route("photo: RAW10 + session type 0x9002 + $OPLUS_MODE [$m] (Find X8 Ultra)", both(OPLUS_MODE, VendorKeyType.INT, "$m"),
                        operatingMode = 0x9002, beside = true, raw10 = true))
                }
            }
        }
        // vivo ignores the session type and current_mode (X100 Ultra), and one of each took its camera service down: the key goes first.
        .let { all -> if (has("vivo.control.forceSensorMode")) all.sortedBy { r -> r.video || r.keys.any { it.name.endsWith(".current_mode") } } else all }
        .sortedByDescending { it.operatingMode != 0 && it.operatingMode in seen }
        // Xiaomi HALs unlock some streams only for the stock camera's client name (PhotonCamera does the same).
        if (routes.isEmpty() || !has("com.xiaomi.sessionparams.clientName")) return routes
        val client = key("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING, "com.android.camera", VendorKeyScope.SESSION)
        return routes.map { it.copy(keys = it.keys + client) } +
            Route("with com.xiaomi.sessionparams.clientName \"com.android.camera\" (added to every route)", probe = false)
    }

    /** Offsets where [size] appears as little-endian u32 or u16 width followed by height ("u16@" prefix). */
    internal fun sizeHits(b: ByteArray, size: MtkImgsensorElf.Size): List<String> {
        fun u16(o: Int) = (b[o].toInt() and 0xff) or ((b[o + 1].toInt() and 0xff) shl 8)
        fun u32(o: Int) = u16(o) or (u16(o + 2) shl 16)
        val out = ArrayList<String>()
        for (o in 0..b.size - 8) if (u32(o) == size.width && u32(o + 4) == size.height) out += "0x%x".format(o)
        // A u32 pair reads as (width, 0) in u16, so the two searches never report the same bytes.
        for (o in 0..b.size - 4) if (u16(o) == size.width && u16(o + 2) == size.height) out += "u16@0x%x".format(o)
        return out
    }

    private fun matchDevices(i: Inputs, d: MtkImgsensorElf.Driver): List<CameraDumpParser.Device> {
        val outs = d.modes.mapNotNull { it.image?.let { s -> MtkImgsensorElf.Size(s.width, s.height) } }.toSet()
        return i.dump?.devices.orEmpty().filter { it.pixelArray in outs }
    }
    /** Public RAW size, only listed in a vendor stream key, or not offered at all (null when nothing matched). */
    private fun offer(devices: List<CameraDumpParser.Device>, size: MtkImgsensorElf.Size): Offer? = when {
        devices.isEmpty() -> null
        devices.any { size in it.rawSizes || size in it.maxResRawSizes } -> Offer.PUBLIC
        devices.any { size in it.vendorRawSizes } -> Offer.VENDOR
        else -> Offer.NONE
    }

    private fun why(m: MtkImgsensorElf.Mode, devices: List<CameraDumpParser.Device>): String? {
        val img = m.image ?: return null
        // RAW8 / sub-megapixel modes are always-on detection streams, not lenses.
        if (img.bits < 10 || img.width.toLong() * img.height < 1_000_000L) return null
        val out = MtkImgsensorElf.Size(img.width, img.height)
        val r = ArrayList<String>()
        when (offer(devices, out)) {
            Offer.NONE -> r += "size not offered by HAL"
            Offer.VENDOR -> r += "size only in a vendor key"
            else -> {}
        }
        if (m.dcg) r += "DCG"
        if (img.bits >= 12) r += "RAW${img.bits} on the wire"
        if ((m.timing?.maxFps ?: 0f) >= 60f) r += "${m.timing!!.maxFps.toInt()} fps"
        if (m.streams.count { it.isImage } > 1) r += "multi-exposure"
        return r.takeIf { it.isNotEmpty() }?.joinToString(", ")
    }

    private fun geometry(t: MtkImgsensorElf.Timing): String {
        val bin = if (t.scaled.width > 0) t.crop.width.toFloat() / t.scaled.width else 1f
        val fov = if (t.crop.width > 0) t.full.width.toFloat() / t.crop.width else 1f
        val parts = ArrayList<String>()
        if (fov > 1.05f) parts += "crop %.1fx".format(Locale.US, fov)
        if (bin > 1.05f) parts += "bin %.0fx".format(Locale.US, bin)
        if (parts.isEmpty()) parts += "full-res"
        return parts.joinToString(" ")
    }

    fun report(i: Inputs): String = buildString {
        append(i.header).append('\n')
        val dump = i.dump
        if (dump != null) {
            append("== HAL camera devices (${dump.devices.size}; public to apps: ${i.publicIds.sorted().joinToString(",")})\n")
            for (d in dump.devices) {
                append("  id ${d.id}${if (d.id !in i.publicIds) " [hidden]" else ""} ${d.facing ?: "?"} array ${d.pixelArray ?: "?"}")
                append(" RAW ${d.rawSizes.joinToString(" ").ifEmpty { "-" }}${if (d.rawHidden) " (not listed, tried)" else ""}")
                if (d.maxResRawSizes.isNotEmpty()) append(" maxRes ${d.maxResRawSizes.joinToString(" ")}")
                if (d.physicalIds.isNotEmpty()) append(" logical of ${d.physicalIds.joinToString(",")}")
                append(" vendorKeys ${d.vendorKeyCount}\n")
                for ((k, v) in d.hints) append("      $k = $v\n")
            }
            append("  vendor tags defined: ${dump.vendorTagCount} in ${dump.vendorSections.size} sections\n\n")
        }
        if (i.drivers.isEmpty() && dump?.devices.orEmpty().none { it.sensorModes.isNotEmpty() }) append("== No sensor mode tables found (no MTK imgsensor tables, no Qualcomm SensorModeTable).\n")
        for (d in i.drivers) {
            val slot = i.bound[d.name]
            val devices = matchDevices(i, d).map { it.id }
            append("== Sensor ${d.name} (${d.module})")
            append(if (slot != null) " fitted as $slot" else if (i.bound.isNotEmpty()) " NOT FITTED (second source)" else "")
            if (devices.isNotEmpty()) append(" -> HAL id ${devices.joinToString(",")}")
            append(", ${d.modes.size} modes${if (!d.layoutKnown) ", timing layout unknown" else ""}\n")
            val matched = matchDevices(i, d)
            for (m in d.modes) {
                val img = m.image
                append("  m%-2d %-12s".format(Locale.US, m.index, m.scenario))
                append(if (img != null) " %-11s RAW%-2d".format(Locale.US, "${img.width}x${img.height}", img.bits) else " (no image stream)")
                m.timing?.let { t ->
                    append(" %5.1f fps %-14s".format(Locale.US, t.maxFps, geometry(t)))
                    append(" read ${t.crop}")
                }
                if (m.dcg) append(" DCG" + (m.saturation?.gainRatio?.takeIf { it > 1000 }?.let { " %.0fx".format(Locale.US, it / 1000f) } ?: ""))
                m.saturation?.let { append(" adc${it.adcBits} black ${it.black} white ${it.white}") }
                if (m.streams.any { it.dataType == 0x30 }) append(" PDAF")
                if (m.streams.count { it.isImage } > 1) append(" exposures ${m.streams.count { it.isImage }}")
                if (img != null) offer(matched, MtkImgsensorElf.Size(img.width, img.height))?.let { append(" ${it.tag}") }
                m.pdInfo?.substringAfter("pd_info", "")?.trim('_')?.takeIf(String::isNotEmpty)?.let { append(" pd:$it") }
                append('\n')
            }
            append('\n')
        }
        val qcomDevices = dump?.devices.orEmpty().filter { it.sensorModes.isNotEmpty() }
        for (d in qcomDevices) {
            append("== Qualcomm sensor modes, HAL id ${d.id}${if (d.id !in i.publicIds) " [hidden]" else ""} ${d.facing ?: "?"}")
            append(" (CamX SensorModeTable, ${d.sensorModes.size} modes)\n")
            val largest = d.sensorModes.maxOf { it.size.width.toLong() * it.size.height }
            for (m in d.sensorModes) {
                val area = m.size.width.toLong() * m.size.height
                val shape = when {
                    area == largest -> "largest"
                    area * 4 <= largest + largest / 20 && area * 4 >= largest - largest / 20 -> "bin 2x of largest"
                    else -> ""
                }
                append("  m%-2d %-11s %3d fps %-17s %s\n".format(Locale.US, m.index, m.size.toString(), m.fps, shape,
                    offer(listOf(d), m.size)?.tag ?: ""))
            }
            if (d.vendorRawSizes.isNotEmpty()) append("  vendor RAW keys: " +
                d.vendorRawSizes.entries.groupBy({ it.value }, { it.key }).entries.joinToString("; ") { (k, v) -> "$k = ${v.joinToString(" ")}" } + "\n")
            append('\n')
        }
        if (i.qcomModules.isNotEmpty()) {
            append("== Qualcomm sensor module files\n")
            i.qcomModules.forEach { append("  $it\n") }; append('\n')
        }
        for ((name, module) in i.qcomSensors) {
            val ids = dump?.devices.orEmpty().filter { i.qcomSensor(it) === module }.map { it.id }
            append("== Qualcomm sensor ${module.sensor} ($name)${if (ids.isNotEmpty()) " -> HAL id ${ids.joinToString(",")}" else ""}, ${module.modes.size} modes\n")
            for (m in module.modes) {
                append("  m%-2d %-11s RAW%-2d %6.1f fps bin %dx".format(Locale.US, m.index, m.size.toString(), m.bits, m.fps, m.binning))
                if (m.x > 0 || m.y > 0) append(" from ${m.x},${m.y}")
                if (m.exposures > 1) append(" pictures ${m.exposures}")
                if (m.pdaf) append(" PDAF")
                if (m.capabilities.isNotEmpty()) append(" caps ${m.capabilities.joinToString(",")}")
                append('\n')
            }
            append('\n')
        }
        if (i.qcomBins.isNotEmpty()) {
            // First step to decoding the compiled sensor XML: where each known mode size sits in each file.
            val sizes = i.dump?.devices.orEmpty().flatMap { it.sensorModes }.map { it.size }.distinct()
            append("== Qualcomm sensor module layout hints (mode sizes found as LE width,height)\n")
            for ((name, bytes) in i.qcomBins) {
                append("  $name (${bytes.size} B)\n")
                val hits = sizes.mapNotNull { sz -> sizeHits(bytes, sz).takeIf { it.isNotEmpty() }?.let { sz to it } }
                if (hits.isEmpty()) append("    no mode size found\n")
                hits.forEach { (sz, h) -> append("    $sz at ${h.take(12).joinToString(" ")}${if (h.size > 12) " ... (${h.size})" else ""}\n") }
            }
            append('\n')
        }
        if (i.camxOverrides.isNotEmpty()) {
            append("== camxoverridesettings.txt (current)\n")
            i.camxOverrides.forEach { append("  $it\n") }; append('\n')
        }
        val cands = candidates(i) + featureCandidates(i)
        append("== Candidates for new lenses (${cands.size})\n")
        for (c in cands) {
            append("  ${c.source} ${c.modeText} (${c.label}): ${c.why}\n")
            append("      no root: ${c.noRoot.joinToString("; ") { it.text }.ifEmpty { "no known switch on this phone" }}\n")
            append("      root:    ${c.root.joinToString("; ").ifEmpty { "no known switch on this phone" }}\n")
        }
        append("  No-root routes only ask the HAL; many firmwares (e.g. Redmi lapis) ignore them without root.\n")
        append("  Mode N = the sensor mode index the switches take. Tier 2 (probe) is not run: nothing was changed.\n\n")
        append("== Camera props (${i.props.size})\n"); i.props.forEach { append("  $it\n") }
        append("\n== HAL lib hashes\n"); i.hashes.forEach { append("  $it\n") }
        if (i.errors.isNotEmpty()) { append("\n== Errors\n"); i.errors.forEach { append("  $it\n") } }
    }

    internal fun export(context: Context, name: String, mime: String, dir: String = EXPORT_DIR, write: (java.io.OutputStream) -> Unit): Uri {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, name); put(MediaStore.Downloads.MIME_TYPE, mime)
            put(MediaStore.Downloads.RELATIVE_PATH, dir); put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.getContentUri("external"), values) ?: throw IOException("insert")
        resolver.openOutputStream(uri, "w")?.use(write) ?: throw IOException("open")
        values.clear(); values.put(MediaStore.Downloads.IS_PENDING, 0); resolver.update(uri, values, null, null)
        return uri
    }

    private fun File.readTextOrEmpty() = if (isFile) readText() else ""
}
