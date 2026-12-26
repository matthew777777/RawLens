// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.After
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test

class LensRecipeTest {
    @After fun clear() { LensRecipe.stored = emptyMap() }

    private fun lensesJson(ids: List<Triple<String, String, String>>, about: String = "\u00d7 \\\"quoted\\\"") = ids.joinToString(",", "[", "]") { (id, base, name) ->
        """{"id":"$id","base":"$base","zoom":"$name","tag":"","description":"$about"}""" }

    /** What [DeviceLensProfiles.apply] leaves in the stores. */
    private fun stores(p: DeviceLensProfiles.Profile): Map<String, Map<String, Any?>> {
        val plan = DeviceLensProfiles.plan(p); val routes = p.lenses.map { it.cameraId }.distinct()
        val vendor = plan.filter { (l, _) -> l.sessionKeys.isNotEmpty() || l.requestKeys.isNotEmpty() || l.entries.isNotEmpty() ||
            l.operatingMode != 0 || l.rawPreviewFps != 0 }.associate { (l, key) -> "profile_$key" to VendorKeyProfile(
                l.sessionKeys.map { VendorKeyEntry(it.first, VendorKeyType.INT, VendorKeyScope.SESSION, "${it.second}") } +
                l.requestKeys.map { VendorKeyEntry(it.first, VendorKeyType.INT, VendorKeyScope.REQUEST, "${it.second}") } + l.entries,
                l.operatingMode, l.rawPreviewFps).toJson() }
        val names = plan.filter { (l, key) -> key == l.cameraId }.joinToString(",", "{", "}") { (l, key) -> "\"$key\":\"${l.name}\"" }
        return LensProfilesBackup.stores.associateWith { store -> when (store) {
            SettingsBackup.STORE_MAIN -> mapOf("selected_lens_ids" to routes.toSet(), "lens_setup_complete" to true,
                LensListStore.KEY_ORDER to routes.joinToString(","), LensListStore.KEY_NAMES to names)
            RawSizePreferenceStore.PREFS_NAME -> plan.mapNotNull { (l, key) -> l.rawSize?.let { "size_$key" to it } }.toMap()
            RawFormatPreferenceStore.PREFS_NAME -> plan.mapNotNull { (l, key) -> l.rawFormat?.let { "format_$key" to it } }.toMap()
            VendorKeyStore.PREFS_NAME -> vendor
            VirtualLensStore.PREFS_NAME -> mapOf("lenses" to lensesJson(plan.filter { (l, key) -> key != l.cameraId }
                .map { (l, key) -> Triple(key.removePrefix("virtual:"), l.cameraId, l.name) }, about = p.name))
            else -> emptyMap()
        } }
    }

    private fun export(p: DeviceLensProfiles.Profile): ByteArray {
        val model = p.models.firstOrNull() ?: "none"; val device = p.devices.firstOrNull()
        val all = stores(p); val name = VirtualLensStore.PREFS_NAME
        return LensProfilesBackup.encode(all + (name to VirtualLensStore.forExport(all.getValue(name),
            p.lenses.map { it.cameraId }.toSet()) { camera, key -> DeviceLensProfiles.recipe(camera, key, model, device) }))
    }

    /** The point of it all: whatever a built-in profile can do, a phone without that profile does after an import. */
    @Test fun everyBuiltInLensSurvivesTheZip() {
        for (p in DeviceLensProfiles.all) {
            val file = LensProfilesBackup.decode(export(p).inputStream()).getValue(VirtualLensStore.PREFS_NAME)
            LensRecipe.stored = LensRecipe.parse(file["recipes"] as String?, strict = true)
            val special = file["lenses_special"] as String? ?: "[]"
            for ((lens, key) in DeviceLensProfiles.plan(p)) {
                val what = "${p.id} ${lens.name}"
                val photo = DeviceLensProfiles.photoLens(lens.cameraId, key, null, "Other phone", null)?.photo
                // It can restart a phone it was not proven on: there the lens takes ordinary photos (SamsungShot.proven).
                assertEquals(what, lens.photo?.takeUnless { it.samsungShot }, photo)
                if (lens.photo?.samsungShot == true) assertEquals(what, lens.photo, LensRecipe.stored.getValue(key).photo)
                assertEquals(what, lens.quad, DeviceLensProfiles.quadLens(lens.cameraId, key, "Other phone") != null)
                assertEquals(what, lens.quad && lens.quadCheck, DeviceLensProfiles.quadLens(lens.cameraId, key, "Other phone")?.quadCheck == true)
                assertEquals(what, lens.companion, DeviceLensProfiles.companion(lens.cameraId, key, "Other phone"))
                assertEquals(what, lens.distortion?.let { LensRecipe(distortion = it).toJson() },
                    ProfileLensDistortion.forCamera(key, "Other phone", null)?.let { LensRecipe(distortion = it).toJson() })
                if (key == lens.cameraId) continue
                // An older RawLens reads only "lenses": a lens it cannot handle must not be in there.
                val needs = LensRecipe(lens.photo, lens.quad, lens.quadCheck, lens.companion, lens.distortion).needed
                val id = "\"${key.removePrefix("virtual:")}\""
                assertEquals(what, needs, id in special)
                assertEquals(what, !needs, id in file.getValue("lenses") as String)
            }
        }
    }

    @Test fun ordinaryLensesExportUnchanged() {
        val values = mapOf("lenses" to lensesJson(listOf(Triple("a", "0", "1x"))), "active" to "a")
        assertEquals(values, VirtualLensStore.forExport(values, setOf("0")) { _, _ -> null })
    }

    /** A found lens keeps its recipe through an export although no profile knows it. */
    @Test fun foundLensesKeepTheirRecipe() {
        val recipe = mapOf("virtual:found" to LensRecipe(quad = true, quadCheck = true))
        val out = VirtualLensStore.forExport(mapOf("lenses" to "[]", "lenses_special" to lensesJson(listOf(Triple("found", "2", "2x"))),
            "recipes" to LensRecipe.toJson(recipe)), emptySet()) { _, _ -> null }
        assertEquals(recipe, LensRecipe.parse(out["recipes"] as String, strict = true))
        assertTrue("found" in out["lenses_special"] as String); assertEquals("[]", out["lenses"])
    }

    @Test fun aNewerOrBrokenRecipeIsRefused() {
        fun strict(json: String) = LensRecipe.parse(json, strict = true)
        assertThrows(LensRecipe.NewerFormat::class.java) { strict("""{"k":{"quad":true,"hologram":1}}""") }
        assertThrows(LensRecipe.NewerFormat::class.java) { strict("""{"k":{"photo":{"width":10,"height":10,"new":true}}}""") }
        for (bad in listOf("""{"k":3}""", """{"k":{"photo":{"width":0,"height":10}}}""", """{"k":{"photo":{"width":30000,"height":30000}}}""",
                """{"k":{"photo":{"width":10,"height":10,"block":3}}}""", """{"k":{"photo":{"width":10,"height":10,"buffers":999}}}""",
                """{"k":{"photo":{"width":10,"height":10,"sessionMode":5}}}""", """{"k":{"quad":"yes"}}""", "[")) {
            assertThrows(bad, IllegalArgumentException::class.java) { strict(bad) }
            assertTrue(bad, LensRecipe.parse(bad).isEmpty())
        }
    }

    /** Motorola Signature 36 MP: only beside a video stream, in a vendor session. */
    @Test fun theProbeWritesWhatItDid() {
        fun outcome(route: RootSensorScan.Route, w: Int, h: Int, block: Int = 1, crop: Int = 0, fps: Int = 0) = SensorModeProbe.Outcome(
            SensorModeProbe.Attempt(RootSensorScan.Candidate("HAL id 2", 9, "", "", listOf(route), emptyList(), fps = fps), route,
                "2", MtkImgsensorElf.Size(w, h), true), SensorModeProbe.Verdict.WORKS, "", crop = crop, block = block)
        val video = outcome(RootSensorScan.Route("v", operatingMode = 0xa0000, video = true), 8000, 4500)
        val photo = SensorModeProbe.recipeOf(video)!!.photo!!
        assertTrue(SensorModeProbe.usable(video))
        assertEquals(0xa0000, photo.sessionMode); assertTrue(photo.preview!!.videoEncode); assertTrue(photo.vendorUsage && photo.binnedGuard)
        // POCO F7: a 60 fps mode is no photo lens.
        assertFalse(SensorModeProbe.usable(outcome(RootSensorScan.Route("v", operatingMode = 0xd0000, video = true), 4096, 2560, fps = 60)))
        val quad = outcome(RootSensorScan.Route("q"), 4000, 3000, block = 2, crop = 2)
        assertTrue(SensorModeProbe.usable(quad)); assertEquals(LensRecipe(quad = true, quadCheck = true), SensorModeProbe.recipeOf(quad))
        assertNull(SensorModeProbe.recipeOf(outcome(RootSensorScan.Route("p"), 4000, 3000)))
        assertFalse(SensorModeProbe.usable(outcome(RootSensorScan.Route("n"), 4000, 3000, block = 3)))
        assertFalse(SensorModeProbe.usable(outcome(RootSensorScan.Route("c", useCase = 6), 4000, 3000)))
        // Xiaomi 14 Ultra 5x: the probe and the built-in profile describe the same session. The profile gives the focus more frames.
        val live = outcome(RootSensorScan.Route("l", listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map {
            VendorKeyEntry("xiaomi.remosaic.enabled", VendorKeyType.BYTE, it, "1") }, operatingMode = 0x9007, useCase = 0x10004L, live = true), 8192, 6144)
        val own = DeviceLensProfiles.photoLens("5", "virtual:dp_xiaomi_14_ultra_H5x", null, "24030PN60G", "aurora")!!.photo!!
        assertEquals(own.copy(buffers = 2, leadFrames = 4, minFrameNs = 0L, onLogicalRequest = true, burstInSession = false, levels = null,
            stillEntries = own.stillEntries.filter { it.name == "xiaomi.remosaic.enabled" }), SensorModeProbe.recipeOf(live)!!.photo)
        assertEquals(10, own.dropFrames)
        val vivo = outcome(RootSensorScan.Route("v", beside = true, vivoGate = true), 8192, 6144)
        assertTrue(SensorModeProbe.recipeOf(vivo)!!.photo!!.vivoIds && !SensorModeProbe.recipeOf(live)!!.photo!!.vivoIds)
        assertTrue(photo.plainPreview && SensorModeProbe.recipeOf(vivo)!!.photo!!.plainPreview && !SensorModeProbe.recipeOf(live)!!.photo!!.plainPreview)
        assertFalse(SensorModeProbe.recipeOf(outcome(RootSensorScan.Route("k", beside = true, previewKeys = true), 8192, 6144))!!.photo!!.plainPreview)
        for (o in listOf(video, quad, live, vivo)) { val one = mapOf("k" to SensorModeProbe.recipeOf(o)!!)
            assertEquals(one, LensRecipe.parse(LensRecipe.toJson(one), strict = true)) }
    }

    /** A ZIP of a built-in profile to send to someone: PROFILE_ZIP=<profile id>=<file>. */
    @Test fun writeProfileZip() {
        val (id, file) = System.getenv("PROFILE_ZIP")?.split('=')?.takeIf { it.size == 2 } ?: emptyList<String>().also { assumeTrue(false) }
        java.io.File(file).writeBytes(export(DeviceLensProfiles.all.first { it.id == id }))
    }
}
