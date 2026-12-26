// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * The known phones as a playground: each is shown to the probe as a stranger that lists nothing but its normal RAW size
 * and its vendor tags. The probe must then try, by itself, the recipe that is known to work there.
 */
class ProbeCoverageTest {
    private data class Recipe(val phone: String, val lens: String, val camera: String, val normal: MtkImgsensorElf.Size,
                              val size: MtkImgsensorElf.Size, val keys: Set<Pair<String, String>>, val mode: Int, val useCase: Long, val raw10: Boolean,
                              /** Android's own full-size way: only on a phone that lists the size for it. */
                              val maxResolution: Boolean = false)

    /** Not what selects the sensor mode: lens position, stabilisation, preview hints. */
    private val ignored = Regex("zoomRatio|opticalStabilization|rawcbinfo|pixelMode|streamType")

    /** Modes as the phone's own table lists them (report of run 20261226_104031), where a mode cannot be guessed from its size. */
    private val listedModes = mapOf(
        ("vivo X100 Ultra" to "4") to listOf(CameraDumpParser.SensorMode(1, MtkImgsensorElf.Size(8160, 6144), 24),
            CameraDumpParser.SensorMode(2, MtkImgsensorElf.Size(4080, 3072), 30), CameraDumpParser.SensorMode(5, MtkImgsensorElf.Size(4080, 3072), 30), CameraDumpParser.SensorMode(14, MtkImgsensorElf.Size(8160, 6144), 24)),
        ("vivo X100 Ultra" to "0") to listOf(CameraDumpParser.SensorMode(0, MtkImgsensorElf.Size(8192, 6144), 15),
            CameraDumpParser.SensorMode(1, MtkImgsensorElf.Size(4096, 3072), 30), CameraDumpParser.SensorMode(12, MtkImgsensorElf.Size(4096, 3072), 30), CameraDumpParser.SensorMode(19, MtkImgsensorElf.Size(4096, 2632), 30)))

    private fun missing(all: List<Recipe>): List<String> = all.groupBy { it.phone }.flatMap { (phone, lenses) ->
        // Every Xiaomi defines its own tags, also where the profile needs none of them.
        val tags = lenses.flatMap { l -> l.keys.map { it.first } }.toSet() + if (phone.startsWith("xiaomi", true)) setOf("xiaomi.app.module") else emptySet()
        var most = 0
        lenses.filterNot { r ->
            // Session type (n + 1) << 16 means sensor mode n: only asked of a phone that lists its modes, as that phone does.
            val modes = if (r.mode > 0xffff) listOf(CameraDumpParser.SensorMode((r.mode shr 16) - 1, r.size, 30)) else listedModes[r.phone to r.camera].orEmpty()
            val d = CameraDumpParser.Device(r.camera, "p", "BACK", r.normal, setOf(r.normal),
                if (r.maxResolution) setOf(r.size) else emptySet(), emptyList(), emptyList(), 0, sensorModes = modes)
            val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(listOf(d), 0, emptyList(), tags),
                setOf(r.camera), emptyList(), emptyList(), emptyList(), "", emptyList())
            val plan = SensorModeProbe.plan(ReportedSettings.candidates(inputs, phone) + RootSensorScan.candidates(inputs) + RootSensorScan.featureCandidates(inputs) +
                RootSensorScan.blindCandidates(inputs, setOf(r.camera)), setOf(r.camera))
            most = maxOf(most, plan.size)
            r.keys.isEmpty() && r.size == r.normal || plan.any { a ->
                a.size == r.size && a.route.useCase == r.useCase && a.route.operatingMode == r.mode && (!r.raw10 || a.route.raw10) &&
                    (!r.maxResolution || a.route.maxRes && a.route.beside && SensorModeProbe.usable(a)) &&
                    a.route.keys.map { it.name to it.value }.toSet().containsAll(r.keys)
            }
        }.also { println("$phone: at most $most tries per camera") }.map { "${it.phone} / ${it.lens}: ${it.size} ${it.keys.joinToString { k -> "${k.first.substringAfterLast('.')}=${k.second}" }} type 0x${it.mode.toString(16)} use 0x${it.useCase.toString(16)}" }
    }

    private fun size(text: String?) = text?.split('x')?.let { MtkImgsensorElf.Size(it[0].toInt(), it[1].toInt()) }

    @Test fun ourProfilesAreRediscovered() {
        // A half-size mode packed into a full-size buffer looks like a fake size to the search. The probe finds it with its own
        // "14-bit test" button, on that phone only; so it does with a mode that only root reaches, and
        // with the Galaxy M35's 50 MP photo, which the search must not try because it can restart the phone, and with
        // the X300 Pro's rear 50 MP photo ("50 MP test").
        val recipes = DeviceLensProfiles.all.flatMap { p -> p.lenses.filterNot { it.photo?.packedHalf == true || it.photo?.samsungShot == true || it.photo?.jpegBeside == true || it.photo?.rootMode != null }.map { l ->
            val normal = size(l.rawSize) ?: MtkImgsensorElf.Size(4096, 3072)
            val photo = l.photo
            val keys = l.sessionKeys.map { it.first to "${it.second}" } + l.requestKeys.map { it.first to "${it.second}" } + l.entries.map { it.name to it.value } +
                photo?.let { it.keys.map { k -> k.first to "${k.second}" } + it.stillKeys.map { k -> k.first to "${k.second}" } +
                    (it.sessionEntries + it.stillEntries).map { e -> e.name to e.value } }.orEmpty()
            // A photo replaces the key values of the viewfinder.
            Recipe(p.name, l.name, l.cameraId, normal, photo?.let { MtkImgsensorElf.Size(it.width, it.height) } ?: normal,
                keys.filterNot { ignored.containsMatchIn(it.first) }.toMap().toList().toSet(),
                photo?.sessionMode?.takeIf { it != 0 } ?: if (photo != null && l.companion == null) 0 else l.operatingMode,
                photo?.useCase ?: 0L, photo?.format == android.graphics.ImageFormat.RAW10,
                photo?.maxResolution == true)
        } }
        check(recipes, 60)
    }

    /** rawr's own profile files: RAWR_PROFILES=<rawr>/app/src/main/cpp/camera/profiles. */
    @Test fun rawrProfilesAreRediscovered() {
        val dir = System.getenv("RAWR_PROFILES")?.let(::File)
        assumeTrue(dir != null && dir.isDirectory)
        fun Any?.at(name: String): Any? = (this as? Map<*, *>)?.get(name)
        fun Any?.int(name: String) = (at(name) as? Number)?.toInt() ?: 0
        fun Any?.size() = if (int("width") > 0) MtkImgsensorElf.Size(int("width"), int("height")) else null
        fun Any?.items() = (this as? List<*>).orEmpty()
        val recipes = dir!!.listFiles()!!.filter { it.extension == "json" }.sorted().flatMap { f ->
            VendorKeyJson.parseObject(f.readText())["lenses"].items().map { l ->
                val raw = l.at("streams").at("raw"); val photo = l.at("streams").at("photo")
                val shown = raw.size() ?: MtkImgsensorElf.Size(4096, 3072)
                val normal = if (raw.at("highResLive") == true) MtkImgsensorElf.Size(shown.width / 2, shown.height / 2) else shown
                Recipe(f.nameWithoutExtension, "${l.at("id")}", "${l.at("camera").at("id")}", normal, photo.size() ?: shown,
                    l.at("vendorKeys").items().map { k -> "${k.at("tag")}" to k.at("values").items().joinToString(",") { "${(it as Number).toInt()}" } }
                        .filterNot { ignored.containsMatchIn(it.first) }.toMap().toList().toSet(),
                    l.at("session").int("opMode"), (photo ?: raw).int("useCase").toLong(), photo.at("format") == "RAW10")
            }
        }
        check(recipes, 40)
    }

    private fun check(recipes: List<Recipe>, atLeast: Int) {
        assert(recipes.size >= atLeast) { "only ${recipes.size} recipes read" }
        val missing = missing(recipes)
        println("${recipes.size - missing.size} of ${recipes.size} recipes would be tried"); missing.forEach { println("  missing $it") }
        assertEquals(emptyList<String>(), missing)
    }
}
