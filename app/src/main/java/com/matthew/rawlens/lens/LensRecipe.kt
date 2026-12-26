// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** GPU-only stream nobody reads; [useCase] is a Camera2 (vendor) stream use case. */
internal data class LensStream(
    val width: Int, val height: Int, val useCase: Long,
    /** Reader format; PRIVATE (GPU-drained dummy) unless a real stream is needed (Xiaomi AF). */
    val format: Int = android.graphics.ImageFormat.PRIVATE,
    /** A video encoder's stream, also filled by the still: Qualcomm then lets the session type pick the sensor mode. */
    val videoEncode: Boolean = false,
    /** A viewfinder companion that stays in every request; otherwise only the start needs it. Sharp: no auto exposure beside RAW alone. */
    val running: Boolean = false,
)

/** rawr's full-size photo stream: the viewfinder stays binned, stills fill a second RAW16 output. */
internal data class LensPhoto(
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
    /** The photo carries vivo's per-photo ids ([VivoCameraGate.stillKeys]) in a separate session too. */
    val vivoIds: Boolean = false,
    /** Typed keys for the photo session (SESSION scope) and its requests (REQUEST scope). */
    val stillEntries: List<VendorKeyEntry> = emptyList(),
    /** Vendor stream use case of the photo output; 0 = none. */
    val useCase: Long = 0L,
    /** Separate session only: stream that repeats beside the photo output, [settleMs] before the still. */
    val preview: LensStream? = null,
    val settleMs: Long = 0L,
    /**
     * PhotonVidCam (feature_test, 9cf85a4d): one session with the ISP preview and the photo output. The still
     * follows the running preview, so focus and OIS are settled; as the first frame of a [separateSession] it
     * came out blurred (X200 Ultra testers, rawr too). Refused by the HAL = the separate session.
     */
    val live: Boolean = false,
    /** Save a buffer the HAL filled from a binned mode at its real (quarter) size, never as full-size (POCO F7 H stills). */
    val binnedGuard: Boolean = false,
    /** Separate session only: vendor operating mode of the photo session (0 = regular; refused = regular retry). */
    val sessionMode: Int = 0,
    /** Separate session only: session parameters and the still use the PREVIEW template and intent. */
    val previewRequests: Boolean = false,
    /** Shortest frame duration of the still (0 = path default), e.g. a full-size mode capped at 15 fps. */
    val minFrameNs: Long = 0L,
    /** Photo reader with CPU read usage whatever its format (OPPO RAW16 full-size modes). */
    val cpuUsage: Boolean = false,
    /** [live] only: the still keys select the sensor mode, so the live session and its preview carry them too. */
    val liveKeys: Boolean = false,
    /**
     * Separate session only: keep the viewfinder's focus distance from the first frame and shoot once the lens
     * rests. Samsung reports no AF convergence there: 40 of 40 stills were exposed with the lens moving.
     */
    val holdFocus: Boolean = false,
    /** Photo reader with [RawSizePreferenceStore.VENDOR_READER_USAGE]: the size is in no public list. */
    val vendorUsage: Boolean = false,
    /** Separate session without [preview]: one frame is thrown away first, so the lens rests during the photo. */
    val leadFrame: Boolean = false,
    /** Like [leadFrame], but this many: the full-size stream runs for a moment before the photo. */
    val leadFrames: Int = 0,
    /** Separate session without [preview]: a stream that is only configured and never filled; the photo waits [settleMs]. */
    val idleStream: LensStream? = null,
    /** The keys go to the logical request, also on physical routes. */
    val onLogicalRequest: Boolean = false,
    /**
     * The sensor mode is half as wide and high as the buffer, and the HAL packs its rows one after another into the
     * first quarter (Motorola Signature 14-bit): the photo is that half-size frame.
     */
    val packedHalf: Boolean = false,
    /**
     * The sensor's picture is half as wide and high as the buffer and sits in its top left quarter, rows at full stride
     * (Xiaomi 15 Ultra tele: 8160x6144 in a 16320x12288 buffer): the photo is that quarter.
     */
    val cornerHalf: Boolean = false,
    /** Rows of the picture when the sensor mode is lower than the buffer: the HAL leaves the rest empty (Xiaomi 15 DCG). 0 = all. */
    val rows: Int = 0,
    /** Black and white of the photo's own sensor mode, when they differ from the viewfinder's and the phone names wrong ones. */
    val levels: Pair<Int, Int>? = null,
    /**
     * Sensor mode that only a root setting reaches: the photo is taken by [RootedPhoto] while [ForcedMode] holds it, and the
     * viewfinder closes for that time. Without root the lens takes no photo.
     */
    val rootMode: Int? = null,
    /** Separate session only: a merge burst takes all its frames in one photo session instead of one session per frame. */
    val burstInSession: Boolean = false,
    /**
     * Separate session only: Android's own full-size way (maximum resolution pixel mode, Android 12). The photo stream and the
     * photo say so, the preview beside it must not.
     */
    val maxResolution: Boolean = false,
    /**
     * Separate session only: the preview beside the photo runs without the photo's keys. On the Xiaomi 15's fixed-focus cameras
     * (14 mm and front) the photo never arrived with them (2026-12-25). That preview hangs there, and the viewfinder comes back
     * only when its waiting frames are thrown away after the photo (5 s); [idleStream] instead is quicker (RawLens Probe 1.87).
     */
    val plainPreview: Boolean = false,
    /** Separate session only: taken as [SamsungShot] says; of the other photo fields only size, levels and [stillKeys] count. */
    val samsungShot: Boolean = false,
    /** Separate session with [preview] only: a full-size JPEG and a normal RAW are taken with the photo, see [JpegBeside]. The photo reader has no usage flag. */
    val jpegBeside: Boolean = false,
) {
    /**
     * Frame rate a separate photo session must name for itself, on the session, its preview and the still: the Xiaomi 15
     * ultra-wide's 50 MP mode runs at 10 fps at most, and in a session made for 30 its picture never arrives. 0 = none.
     */
    val slowFps: Int get() = if (separateSession && minFrameNs == 100_000_000L) 10 else 0

    /** Samsung reads its keys from the logical request, also on physical routes (rawr). */
    val logicalKeys: Boolean get() = onLogicalRequest || samsungShot || preview != null || useCase == SAMSUNG_RAW_USE_CASE
    /** Session and request entries of the live session. */
    fun liveProfile(): VendorKeyProfile = profile()
        .mergedWith(scoped(VendorKeyScope.SESSION)).mergedWith(scoped(VendorKeyScope.REQUEST))
    /** Keys of the preview beside the photo. */
    fun previewProfile(): VendorKeyProfile = if (plainPreview) VendorKeyProfile() else scoped(VendorKeyScope.REQUEST)
    /** Frames thrown away before the photo. */
    val dropFrames: Int get() = maxOf(leadFrames, if (leadFrame) 1 else 0)
    val cpuReadable: Boolean get() = format == android.graphics.ImageFormat.RAW10 || cpuUsage
    /** "50 MP" for 8064x6048 to 8192x6144, but 36 and 48 as they are. */
    val megapixels: Int get() {
        val exact = width.toLong() * (if (rows > 0) rows else height) / (if (packedHalf || cornerHalf) 4e6 else 1e6)
        val tens = Math.round(exact / 10).toInt() * 10
        return if (Math.abs(tens - exact) <= exact * 0.03) tens else Math.round(exact).toInt()
    }
    /** 2x2 sums multiply the levels. */
    val levelScale: Double get() = if (block == 4) 4.0 else 1.0
    /** Levels of the stored photo, from the lens's own ([lens]). */
    fun levelsOf(lens: DngMetadataOverrides): DngMetadataOverrides = when {
        levels != null -> lens.copy(blackLevels = List(4) { levels.first.toDouble() }, whiteLevel = levels.second.toDouble())
        levelScale == 1.0 -> lens
        // 4x4 frames are stored as sums; without pinned levels use the mode's own 10-bit ones.
        else -> lens.copy(blackLevels = (lens.blackLevels ?: List(4) { 64.0 }).map { it * levelScale },
            whiteLevel = (lens.whiteLevel ?: 1023.0) * levelScale)
    }

    fun profile(): VendorKeyProfile = VendorKeyProfile(keys.flatMap { (name, value) ->
        VendorKeyScope.entries.map { VendorKeyEntry(name, VendorKeyType.INT, it, value.toString()) }
    } + sessionEntries)

    /** Names the session must accept. */
    val sessionKeyNames: List<String> get() = keys.map { it.first } + sessionEntries.map { it.name }
    fun scoped(scope: VendorKeyScope): VendorKeyProfile = VendorKeyProfile(stillKeys.map { (name, value) ->
        VendorKeyEntry(name, VendorKeyType.INT, scope, value.toString())
    } + stillEntries.filter { it.scope == scope })

    companion object { const val SAMSUNG_RAW_USE_CASE = 131072L }
}

/** Rational (OpenCV) lens calibration, see [ProfileLensDistortion]. */
data class LensDistortion(
    val width: Int, val height: Int,
    val fx: Double, val fy: Double, val cx: Double, val cy: Double,
    /** k1, k2, p1, p2, k3, k4, k5, k6 (OpenCV order). */
    val k: DoubleArray,
    /** WarpRectilinear2 radial kr0..kr14 (powers of r) and tangential kt0, kt1. */
    val warpKr: DoubleArray,
    val warpKt: DoubleArray,
) {
    /** Source pixel (distorted frame) of corrected pixel ([x], [y]). */
    fun sourcePixel(x: Double, y: Double): Pair<Double, Double> {
        val u = (x - cx) / fx
        val v = (y - cy) / fy
        val r2 = u * u + v * v
        val radial = (1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]))) / (1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])))
        val xd = u * radial + 2 * k[2] * u * v + k[3] * (r2 + 2 * u * u)
        val yd = v * radial + k[2] * (r2 + 2 * v * v) + 2 * k[3] * u * v
        return (cx + xd * fx) to (cy + yd * fy)
    }
}

/**
 * What a lens needs beyond keys, size and format: its photo stream, Quad pixels, a helper stream, a calibration.
 * Built-in profiles state it in code; this is the same thing as data, so a lens profile ZIP and RawLens Probe can
 * carry every lens. Field names are the file format: add, never rename.
 */
internal data class LensRecipe(
    val photo: LensPhoto? = null,
    val quad: Boolean = false,
    val quadCheck: Boolean = false,
    val companion: LensStream? = null,
    val distortion: LensDistortion? = null,
    /** The phone gives this lens only to the app of this name, see [PackageSpoof]. */
    val callerPackage: String? = null,
    /** Rows of a photo that hold a picture, when an ordinary lens leaves the last ones empty; 0 = all. */
    val rows: Int = 0,
) {
    /** False = an ordinary lens. */
    val needed: Boolean get() = photo != null || quad || companion != null || distortion != null || callerPackage != null || rows > 0

    fun toJson(): String = obj(listOf(
        "photo" to photo?.let(::photoJson), "quad" to flag(quad), "quadCheck" to flag(quadCheck),
        "companion" to companion?.let(::streamJson), "distortion" to distortion?.let { d -> obj(listOf(
            "width" to "${d.width}", "height" to "${d.height}",
            "camera" to numbers(d.fx, d.fy, d.cx, d.cy), "k" to numbers(*d.k),
            "warpKr" to numbers(*d.warpKr), "warpKt" to numbers(*d.warpKt))) },
        "callerPackage" to callerPackage?.let { "\"${VendorKeyJson.esc(it)}\"" }, "rows" to number(rows.toLong())))

    /** Made by a newer RawLens: using it without the parts we do not know would give wrong pictures. */
    class NewerFormat(what: String) : IllegalArgumentException("This lens profile needs a newer RawLens ($what)")

    companion object {
        /** Recipes of the lens store by settings key; [VirtualLensStore] keeps it current. */
        @Volatile var stored: Map<String, LensRecipe> = emptyMap()

        private const val MAX_PIXELS = 250_000_000L
        private val PACKAGE = Regex("[A-Za-z][A-Za-z0-9_]*(\\.[A-Za-z][A-Za-z0-9_]*)+")

        fun toJson(recipes: Map<String, LensRecipe>): String =
            obj(recipes.toSortedMap().map { (key, recipe) -> key to recipe.toJson() })

        /** [strict] throws on a bad recipe (import); otherwise it is left out, and its lens with it. */
        fun parse(json: String?, strict: Boolean = false): Map<String, LensRecipe> {
            if (json.isNullOrBlank()) return emptyMap()
            val root = try { VendorKeyJson.parseObject(json) } catch (e: IllegalArgumentException) { if (strict) throw e else return emptyMap() }
            return root.mapNotNull { (key, value) ->
                try { key to of(value) } catch (e: IllegalArgumentException) { if (strict) throw e else null }
            }.toMap()
        }

        private fun of(value: Any?): LensRecipe = Fields(value).run {
            LensRecipe(photo = child("photo")?.let(::photoOf), quad = flag("quad"), quadCheck = flag("quadCheck"),
                companion = child("companion")?.let(::streamOf), distortion = child("distortion")?.let(::distortionOf),
                callerPackage = packageName("callerPackage"),
                rows = int("rows", 0, 0..65535).also { require(it % 2 == 0) { "Bad rows" } }).also { done() }
        }

        private fun photoJson(p: LensPhoto): String = obj(listOf(
            "width" to "${p.width}", "height" to "${p.height}", "separateSession" to flag(p.separateSession),
            "keys" to ints(p.keys), "stillKeys" to ints(p.stillKeys), "buffers" to "${p.buffers}", "block" to "${p.block}",
            "colourOrder" to p.colourOrder?.toString(), "format" to "${p.format}", "sessionEntries" to entries(p.sessionEntries),
            "vivoStill" to flag(p.vivoStill), "vivoIds" to flag(p.vivoIds), "stillEntries" to entries(p.stillEntries), "useCase" to number(p.useCase),
            "preview" to p.preview?.let(::streamJson), "settleMs" to number(p.settleMs), "live" to flag(p.live),
            "binnedGuard" to flag(p.binnedGuard), "sessionMode" to number(p.sessionMode.toLong()),
            "previewRequests" to flag(p.previewRequests), "minFrameNs" to number(p.minFrameNs), "cpuUsage" to flag(p.cpuUsage),
            "liveKeys" to flag(p.liveKeys), "holdFocus" to flag(p.holdFocus), "vendorUsage" to flag(p.vendorUsage),
            "leadFrame" to flag(p.leadFrame), "leadFrames" to number(p.leadFrames.toLong()),
            "idleStream" to p.idleStream?.let(::streamJson), "onLogicalRequest" to flag(p.onLogicalRequest),
            "packedHalf" to flag(p.packedHalf), "cornerHalf" to flag(p.cornerHalf), "rows" to number(p.rows.toLong()), "blackLevel" to p.levels?.first?.toString(), "whiteLevel" to p.levels?.second?.toString(),
            "rootMode" to p.rootMode?.toString(), "burstInSession" to flag(p.burstInSession), "maxResolution" to flag(p.maxResolution),
            "plainPreview" to flag(p.plainPreview), "samsungShot" to flag(p.samsungShot), "jpegBeside" to flag(p.jpegBeside)))

        private fun photoOf(f: Fields) = LensPhoto(
            width = f.size("width"), height = f.size("height"), separateSession = f.flag("separateSession"),
            keys = f.ints("keys"), stillKeys = f.ints("stillKeys"), buffers = f.int("buffers", 4, 1..8),
            block = f.int("block", 1, 1..4).also { require(it != 3) { "Unknown colour block" } },
            colourOrder = f.int("colourOrder", -1, -1..3).takeIf { it >= 0 },
            format = f.int("format", android.graphics.ImageFormat.RAW_SENSOR, 1..0xffff), sessionEntries = f.entries("sessionEntries"),
            vivoStill = f.flag("vivoStill"), vivoIds = f.flag("vivoIds"), stillEntries = f.entries("stillEntries"), useCase = f.long("useCase", 0L..Long.MAX_VALUE),
            preview = f.child("preview")?.let(::streamOf), settleMs = f.long("settleMs", 0L..5000L), live = f.flag("live"),
            binnedGuard = f.flag("binnedGuard"), sessionMode = f.int("sessionMode", 0, 0..Int.MAX_VALUE).also {
                require(VendorSessionAttempt.validMode(it)) { "Unknown session mode" } },
            previewRequests = f.flag("previewRequests"), minFrameNs = f.long("minFrameNs", 0L..1_000_000_000L), cpuUsage = f.flag("cpuUsage"),
            liveKeys = f.flag("liveKeys"), holdFocus = f.flag("holdFocus"), vendorUsage = f.flag("vendorUsage"),
            leadFrame = f.flag("leadFrame"), leadFrames = f.int("leadFrames", 0, 0..10),
            idleStream = f.child("idleStream")?.let(::streamOf), onLogicalRequest = f.flag("onLogicalRequest"),
            packedHalf = f.flag("packedHalf"), cornerHalf = f.flag("cornerHalf"), rows = f.int("rows", 0, 0..65535),
            levels = (f.int("blackLevel", 0, 0..65535) to f.int("whiteLevel", 0, 0..65535)).takeIf { it != 0 to 0 }
                ?.also { require(it.first < it.second) { "Bad photo levels" } },
            rootMode = f.int("rootMode", -1, 0..31).takeIf { it >= 0 },
            burstInSession = f.flag("burstInSession"), maxResolution = f.flag("maxResolution"), plainPreview = f.flag("plainPreview"),
            samsungShot = f.flag("samsungShot"), jpegBeside = f.flag("jpegBeside"),
        ).also {
            require(it.width.toLong() * it.height <= MAX_PIXELS) { "Photo too large" }
            require(it.rows <= it.height && it.rows % 2 == 0) { "Bad photo rows" }
            require(!it.jpegBeside || it.separateSession && it.preview != null) { "A JPEG beside the photo needs its own session and a preview" }
            f.done()
        }

        private fun streamJson(s: LensStream): String = obj(listOf("width" to "${s.width}", "height" to "${s.height}",
            "useCase" to number(s.useCase), "format" to "${s.format}", "videoEncode" to flag(s.videoEncode), "running" to flag(s.running)))

        private fun streamOf(f: Fields) = LensStream(f.size("width"), f.size("height"), f.long("useCase", 0L..Long.MAX_VALUE),
            f.int("format", android.graphics.ImageFormat.PRIVATE, 1..0xffff), f.flag("videoEncode"), f.flag("running")).also { f.done() }

        private fun distortionOf(f: Fields): LensDistortion {
            val c = f.numbers("camera", 4)
            return LensDistortion(f.size("width"), f.size("height"), c[0], c[1], c[2], c[3], f.numbers("k", 8),
                f.numbers("warpKr", 15), f.numbers("warpKt", 2)).also { f.done() }
        }

        private fun obj(fields: List<Pair<String, String?>>) = fields.filter { it.second != null }
            .joinToString(",", "{", "}") { (name, value) -> "\"${VendorKeyJson.esc(name)}\":$value" }
        private fun flag(on: Boolean) = if (on) "true" else null
        private fun number(value: Long) = if (value != 0L) "$value" else null
        /** As text: every double comes back exactly. */
        private fun numbers(vararg values: Double) = values.joinToString(" ", "\"", "\"")
        private fun ints(keys: List<Pair<String, Int>>) = keys.takeIf { it.isNotEmpty() }
            ?.joinToString(",", "[", "]") { (name, value) -> "[\"${VendorKeyJson.esc(name)}\",$value]" }
        private fun entries(list: List<VendorKeyEntry>) = list.takeIf { it.isNotEmpty() }?.joinToString(",", "[", "]") { it.toJson() }
    }

    /** One JSON object; every field is asked for by name, and what nobody asked for is from a newer version. */
    private class Fields(value: Any?) {
        private val map = (value as? Map<*, *> ?: throw IllegalArgumentException("Bad lens recipe"))
        private val seen = HashSet<Any?>()
        private fun at(name: String): Any? { seen += name; return map[name] }
        fun done() { (map.keys - seen).firstOrNull()?.let { throw NewerFormat("$it") } }
        fun flag(name: String): Boolean = when (val v = at(name)) { null -> false; is Boolean -> v; else -> bad(name) }
        fun long(name: String, allowed: LongRange, default: Long = 0L): Long =
            (at(name) ?: return default).let { it as? Long ?: bad(name) }.also { if (it !in allowed) bad(name) }
        fun int(name: String, default: Int, allowed: IntRange): Int =
            long(name, allowed.first.toLong()..allowed.last.toLong(), default.toLong()).toInt()
        fun size(name: String): Int = int(name, 0, 1..32768).also { if (it == 0) bad(name) }
        fun packageName(name: String): String? = at(name)?.let { v ->
            (v as? String)?.takeIf { it.length <= 200 && PACKAGE.matches(it) } ?: bad(name) }
        fun child(name: String): Fields? = at(name)?.let { Fields(it) }
        fun numbers(name: String, count: Int): DoubleArray = (at(name) as? String)?.split(' ')?.map { it.toDoubleOrNull() ?: bad(name) }
            ?.takeIf { it.size == count && it.all(Double::isFinite) }?.toDoubleArray() ?: bad(name)
        private fun list(name: String): List<*> = when (val v = at(name)) { null -> emptyList<Any>(); is List<*> -> v; else -> bad(name) }
        fun ints(name: String): List<Pair<String, Int>> = list(name).map { row ->
            val (key, value) = (row as? List<*>)?.takeIf { it.size == 2 } ?: bad(name)
            val number = (value as? Long)?.takeIf { it in Int.MIN_VALUE..Int.MAX_VALUE } ?: bad(name)
            VendorKeyEntry(key as? String ?: bad(name), VendorKeyType.INT, VendorKeyScope.REQUEST, "$number").validate()
            key to number.toInt()
        }
        @Suppress("UNCHECKED_CAST")
        fun entries(name: String): List<VendorKeyEntry> = list(name).map {
            VendorKeyEntry.fromJson(it as? Map<String, Any?> ?: bad(name)) }.also { VendorKeyProfile(it).validate() }
        private fun bad(name: String): Nothing = throw IllegalArgumentException("Bad lens recipe: $name")
    }
}
