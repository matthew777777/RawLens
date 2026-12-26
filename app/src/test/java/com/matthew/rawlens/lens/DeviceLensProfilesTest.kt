// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class DeviceLensProfilesTest {
    @Test fun matchesByModelOnly() {
        assertEquals(listOf("vivo_x300_ultra"), DeviceLensProfiles.matching("V2562").map { it.id })
        assertEquals(listOf("oppo_x9u_standard", "oppo_x9u_no_ois"), DeviceLensProfiles.matching(" CPH2841 ").map { it.id })
        listOf("PKJ110", "PKU110").forEach { model ->
            assertEquals(model, listOf("oppo_x8u"), DeviceLensProfiles.matching(model).map { it.id })
        }
        assertTrue(DeviceLensProfiles.matching("Pixel 9").isEmpty())
    }

    @Test fun firstLensPerCameraUsesRouteLaterOnesVirtual() {
        val ultra = DeviceLensProfiles.all.first { it.id == "vivo_x300_ultra" }
        val keys = DeviceLensProfiles.plan(ultra).associate { (lens, key) -> lens.name to key }
        assertEquals("4", keys["L14"])
        assertEquals("virtual:dp_vivo_x300_ultra_D14", keys["D14"])
        assertEquals("5", keys["L85"])
        assertEquals("virtual:dp_vivo_x300_ultra_Z340", keys["Z340"])
    }

    @Test fun profilesFitStoreLimits() {
        DeviceLensProfiles.all.forEach { profile ->
            assertEquals(profile.id, profile.lenses.size, profile.lenses.map { it.name }.distinct().size)
            profile.lenses.forEach { lens ->
                assertTrue(lens.name, lens.name.length <= LensListStore.NAME_MAX_LENGTH)
                assertTrue(lens.name, lens.name.length <= VirtualLens.MAX_ZOOM)
                assertTrue(lens.rawFormat == null || lens.rawFormat == "RAW10")
                assertTrue(lens.rawSize == null || RawSizePreferenceStore.isPlausibleSize(lens.rawSize))
            }
        }
    }

    @Test fun vivoUltraRequiresMatchingSessionModeAndRoute() {
        val mode = VendorKeyProfile(listOf(
            VendorKeyEntry(DeviceLensProfiles.FORCE_MODE, VendorKeyType.INT, VendorKeyScope.SESSION, "31")
        ))
        val stream = DeviceLensProfiles.vivoUltraStream("3", "3", mode, "V2562")
        assertEquals("RAW10", stream?.rawFormat)
        assertEquals("4080x3064", stream?.rawSize)
        assertNull(DeviceLensProfiles.vivoUltraStream("3", "3", VendorKeyProfile(), "V2562"))
        assertNull(DeviceLensProfiles.vivoUltraStream("4", "4", mode, "V2562"))
    }

    @Test fun fullSizeLensByProfileKeyOrPlainResolution() {
        val byKey = DeviceLensProfiles.photoLens("5", "virtual:dp_vivo_x200_ultra_F85", null, "V2454DA")
        assertEquals(4, byKey?.photo?.block)
        assertEquals("H35", DeviceLensProfiles.photoLens("3", "3", "8192x6144", "V2562")?.name)
        assertEquals("F85", DeviceLensProfiles.photoLens("5", "5", "16320x12288", "V2562")?.name)
        assertNull(DeviceLensProfiles.photoLens("3", "3", null, "V2562"))
        assertNull(DeviceLensProfiles.photoLens("3", "3", "8192x6144", "Pixel 9"))
        DeviceLensProfiles.all.flatMap { it.lenses }.mapNotNull { it.photo }.forEach {
            it.profile().validate()
            it.scoped(VendorKeyScope.REQUEST).validate()
        }
    }

    @Test fun x200UltraTakes50MpBesideThePreview() {
        val photos = DeviceLensProfiles.matching("V2454DA").single().lenses.mapNotNull { l -> l.photo?.let { l.name to it } }.toMap()
        assertEquals(setOf("H14", "H35", "Q35", "H85", "HSELF"), photos.filterValues { it.live }.keys)
        // The separate session stays as the fallback, and the live session gets no session keys.
        assertTrue(photos.values.all { it.separateSession && it.sessionKeyNames.isEmpty() })
        assertTrue(DeviceLensProfiles.templateOis("V2454DA") && DeviceLensProfiles.previewIntent("V2454DA"))
        assertFalse(DeviceLensProfiles.templateOis("CPH2841"))
    }

    @Test fun s26UltraFullSizeLensesUseTheirOwnPhotoSession() {
        val model = "SM-S948B"
        val prefix = "virtual:dp_samsung_s26_ultra_"
        assertEquals("H0.6", DeviceLensProfiles.photoLens("20/58", "${prefix}H0.6", null, model)?.name)
        assertEquals("H5x", DeviceLensProfiles.photoLens("20/54", "20/54", null, model)?.name)
        assertNull(DeviceLensProfiles.photoLens("20/58", "20/58", null, model))
        val main = DeviceLensProfiles.photoLens("0", "${prefix}H1x", null, model)!!.photo!!
        assertTrue(main.separateSession && main.preview != null)
        // Live first; the separate session is what a refusal falls back to. Its keys select the sensor mode.
        assertTrue(main.live && main.liveKeys && main.holdFocus)
        assertEquals(7, main.liveProfile().entries.size)
        main.liveProfile().validate()
        // streamType is a request key only; the 12 MP viewfinder session gets none of them.
        assertEquals(3, main.scoped(VendorKeyScope.SESSION).entries.size)
        assertEquals(4, main.scoped(VendorKeyScope.REQUEST).entries.size)
        assertTrue(main.profile().entries.isEmpty())
        assertEquals(1920, DeviceLensProfiles.companion("20/58", "20/58", model)?.width)
        assertEquals(1920, DeviceLensProfiles.companion("20/58", "${prefix}H0.6", model)?.width)
        assertNull(DeviceLensProfiles.companion("0", "0", model))
        assertNull(DeviceLensProfiles.companion("20/58", "20/58", "Pixel 9"))
        // A quarter-full buffer is checked on the copy: the size must survive the crop.
        assertEquals(8160 to 6120, FullSizeRaw.cropSize(8160, 6120, 4080, 3060))
    }

    @Test fun s26UltraKeepsAllLensesWhenItsHiddenCamerasAreNotListed() {
        // SM-S948B log 2026-12-21: only 1x and H1x were left of the profile.
        val listed = setOf("0", "1", "2", "3", "5", "6", "7", "0/2", "0/5", "0/6", "0/7")
        val model = "SM-S948B"
        val profile = DeviceLensProfiles.matching(model, null).single()
        assertEquals(profile, DeviceLensProfiles.resolve(profile) { true })
        val resolved = DeviceLensProfiles.resolve(profile) { it in listed }
        assertEquals(mapOf("0.6x" to "0/2", "1x" to "0", "3x" to "0/6", "5x" to "0/7", "H0.6" to "0/2", "H1x" to "0",
            "H5x" to "0/7", "UW60" to "2", "SELF" to "1"), resolved.lenses.associate { it.name to it.cameraId })
        // Loaded settings keys must lead back to the same lens.
        DeviceLensProfiles.plan(resolved).forEach { (lens, key) ->
            val found = DeviceLensProfiles.photoLens(lens.cameraId, key, null, model, null)
            assertEquals(lens.name.takeIf { lens.photo != null }, found?.name)
        }
        assertNull(DeviceLensProfiles.companion("0/2", "0/2", model))
        val without7 = DeviceLensProfiles.resolve(profile) { it in listed && it != "0/7" }
        assertEquals(listOf("0.6x", "1x", "3x", "H0.6", "H1x", "UW60", "SELF"), without7.lenses.map { it.name })
    }

    /** Galaxy S24 (Exynos): 8160x6120 restarted the whole phone, and H1x asks for just that. */
    @Test fun exynosGalaxiesGetNo50MpLens() {
        fun names(model: String, exynos: Boolean) = DeviceLensProfiles.matching(model, null, exynos).single().lenses.map { it.name }
        assertEquals(listOf("0.6x", "1x", "3x", "SELF", "SELF2"), names("SM-S921B", true))
        assertEquals("samsung_s24_exynos", DeviceLensProfiles.matching("SM-S921B", "e1s", true).single().id)
        assertEquals(listOf("0.6x", "1x", "3x"), names("SM-S926B", true))
        assertEquals(listOf("0.6x", "1x", "3x", "H1x"), names("SM-S921U", false))
        DeviceLensProfiles.all.filter { it.id.startsWith("samsung_") }.forEach { p ->
            assertTrue(p.id, DeviceLensProfiles.matching(p.models.first(), null, true).single().lenses.all { it.photo == null || it.photo!!.samsungShot })
        }
    }

    /** Galaxy M35: 10 of 10 photos the way of SamsungShot on camera 0; any other way, camera or Exynos phone can restart. */
    @Test fun m35TakesItsFullSizePhotoOnlyTheProvenWay() {
        val lenses = DeviceLensProfiles.matching("SM-M356B", "m35x", true).single().lenses
        assertEquals(listOf("0.6x", "1x", "H1x"), lenses.map { it.name })
        val shots = DeviceLensProfiles.all.flatMap { p -> p.lenses.filter { it.photo?.samsungShot == true }.map { p.id to it } }
        assertEquals(listOf("samsung_m35"), shots.map { it.first })
        val lens = shots.single().second
        assertEquals("0", lens.cameraId)
        val photo = lens.photo!!
        assertTrue(photo.separateSession && photo.vendorUsage && photo.cpuUsage && !photo.live && photo.preview == null && !photo.burstInSession)
        assertEquals(listOf(8160, 6120, 1), listOf(photo.width, photo.height, photo.buffers))
        assertEquals(listOf("samsung.android.control.cameraClient" to "4"), photo.scoped(VendorKeyScope.SESSION).entries.map { it.name to it.value })
        // The preview must not carry the photo's own key.
        assertEquals(listOf("samsung.android.control.cameraClient" to "4"), photo.scoped(VendorKeyScope.REQUEST).entries.map { it.name to it.value })
        val recipe = mapOf("k" to LensRecipe(photo = photo))
        assertEquals(recipe, LensRecipe.parse(LensRecipe.toJson(recipe), strict = true))
        assertTrue(SamsungShot.proven("0", "SM-M356B"))
        for ((camera, model) in listOf("23" to "SM-M356B", "0" to "SM-S921B", "0" to "SM-M346B", null to "SM-M356B")) assertFalse(SamsungShot.proven(camera, model))
    }

    @Test fun onlyARestartDuringThePhotoTurnsItOff() {
        assertTrue(SamsungShot.restarted(7, 8, began = 1_000_000, bootedAt = 1_020_000))
        assertFalse("same boot", SamsungShot.restarted(7, 7, began = 1_000_000, bootedAt = 1_020_000))
        assertFalse("restarted the next day", SamsungShot.restarted(7, 8, began = 1_000_000, bootedAt = 87_400_000))
    }

    @Test fun everyGalaxyProfileIsConsistent() {
        val galaxies = DeviceLensProfiles.all.filter { it.id.startsWith("samsung_") }
        assertEquals(11, galaxies.size)
        val models = galaxies.flatMap { it.models }
        assertEquals("a model in two profiles", models.size, models.toSet().size)
        assertEquals("samsung_s_fold_50mp", DeviceLensProfiles.matching("SM-S9210", null).single().id)
        assertEquals("samsung_s25_ultra", DeviceLensProfiles.matching("SM-S938U1", null).single().id)
        galaxies.forEach { profile ->
            val model = profile.models.first()
            assertEquals(profile.id, profile.lenses.size, profile.lenses.map { it.name }.toSet().size)
            DeviceLensProfiles.plan(profile).forEach { (lens, key) ->
                assertEquals("${profile.id} ${lens.name}", lens.name.takeIf { lens.photo != null },
                    DeviceLensProfiles.photoLens(lens.cameraId, key, null, model, null)?.name)
                lens.photo?.let { it.profile().validate(); it.liveProfile().validate(); assertTrue(it.logicalKeys) }
            }
        }
        // The app's default main route on Galaxy phones stays a plain 12 MP lens.
        assertNull(DeviceLensProfiles.photoLens("0/5", "0/5", null, "SM-S928B", null))
        val inSession = DeviceLensProfiles.matching("SM-S938B", null).single().lenses.first { it.name == "H1x" }.photo!!
        assertFalse(inSession.separateSession || inSession.live)
        assertEquals(4, inSession.profile().entries.size)
    }

    @Test fun fullSizeCropDropsTheBuffersPadding() {
        assertEquals(8160 to 6144, FullSizeRaw.cropSize(8192, 6144, 4080, 3072))
        assertEquals(16320 to 12256, FullSizeRaw.cropSize(16320, 12256, 4080, 3064))
        assertEquals(8192 to 6144, FullSizeRaw.cropSize(8192, 6144, 0, 0))
    }

    @Test fun pocoF7MatchesByModelAndDevice() {
        assertEquals(listOf("poco_f7"), DeviceLensProfiles.matching("25053PCD1G").map { it.id })
        assertEquals(listOf("poco_f7"), DeviceLensProfiles.matching("25053PCD1I", null).map { it.id })
        assertEquals(listOf("poco_f7"), DeviceLensProfiles.matching("unknown-model", "onyx").map { it.id })
        assertEquals(listOf("poco_f7"), DeviceLensProfiles.matching("unknown-model", "ONYX").map { it.id })
        assertTrue(DeviceLensProfiles.matching("unknown-model", null).isEmpty())
    }

    @Test fun pocoF7MainLensesAndFullSizePhotoRoute() {
        val profile = DeviceLensProfiles.all.first { it.id == "poco_f7" }
        val keys = DeviceLensProfiles.plan(profile).associate { (lens, key) -> lens.name to key }
        assertEquals("0", keys["1x"])
        assertEquals("virtual:dp_poco_f7_H1x", keys["H1x"])
        assertEquals("virtual:dp_poco_f7_60fps", keys["60fps"])
        val byName = profile.lenses.associateBy { it.name }
        assertEquals("4096x3072", byName["1x"]?.rawSize)
        assertEquals("4096x2304", byName["60fps"]?.rawSize)
        assertEquals(60, byName["60fps"]?.rawPreviewFps)
        assertEquals(0, byName["H1x"]?.operatingMode)
        // H1x: 50 MP still beside the binned live viewfinder, HAL-remosaiced Bayer (block 1).
        val lens = DeviceLensProfiles.photoLens("0", "virtual:dp_poco_f7_H1x", null, "25053PCD1G")
        assertEquals("H1x", lens?.name)
        assertEquals("H1x", DeviceLensProfiles.photoLens("0", "virtual:dp_poco_f7_H1x", null, "unknown", "onyx")?.name)
        assertNull(DeviceLensProfiles.photoLens("0", "0", null, "25053PCD1G"))
        val photo = lens!!.photo!!
        assertEquals(8192, photo.width)
        assertEquals(6144, photo.height)
        assertEquals(1, photo.block)
        // Separate still session (PhotonCamera shape): the mixed session starved the binned
        // preview once the sensor latched into row 0 (logcat 2026-12-13, camera error 4).
        assertTrue(photo.separateSession)
        assertFalse(photo.vivoStill)
        assertTrue(photo.binnedGuard)
        assertEquals(0x80103L, photo.useCase)
        assertEquals(640, photo.preview?.width)
        assertEquals(480, photo.preview?.height)
        assertEquals(1500L, photo.settleMs)
        assertEquals(android.graphics.ImageFormat.YUV_420_888, photo.preview?.format)
        // No session keys of its own; the still selects sensor-mode row 0 + remosaic (17U recipe).
        assertTrue(photo.sessionKeyNames.isEmpty())
        assertTrue(photo.profile().sessionEntries().isEmpty())
        val still = photo.scoped(VendorKeyScope.REQUEST)
        assertEquals(
            listOf(VendorSensorModePolicy.CURRENT_MODE, "xiaomi.remosaic.enabled"),
            still.entries.map { it.name })
        assertEquals(VendorKeyType.INT_ARRAY, still.entries[0].type)
        assertEquals("0", still.entries[0].value)
        assertEquals(VendorKeyType.BYTE, still.entries[1].type)
        assertEquals("1", still.entries[1].value)
        photo.profile().validate()
        still.validate()
    }

    @Test fun pocoF7NativeQuadTwinIsRow1WithoutRemosaic() {
        val profile = DeviceLensProfiles.all.first { it.id == "poco_f7" }
        assertTrue(profile.probeNativeQuad)
        // Not in the static plan: it only joins the switcher after a successful probe.
        assertNull(profile.lenses.firstOrNull { it.name == "H1xQ" })
        val twin = DeviceLensProfiles.nativeQuadLens(profile)!!
        assertEquals("H1xQ", twin.name)
        assertEquals("0", twin.cameraId)
        val photo = twin.photo!!
        assertEquals(2, photo.block)
        assertTrue(photo.separateSession)
        assertEquals(0x80103L, photo.useCase)
        assertEquals(8192, photo.width)
        val still = photo.scoped(VendorKeyScope.REQUEST)
        assertEquals(listOf(VendorSensorModePolicy.CURRENT_MODE), still.entries.map { it.name })
        assertEquals(VendorKeyType.INT_ARRAY, still.entries.single().type)
        assertEquals("1", still.entries.single().value)
        photo.profile().validate()
        still.validate()
        // Resolvable by its virtual key once the probe has added it.
        assertEquals("H1xQ", DeviceLensProfiles.photoLens(
            "0", "virtual:dp_poco_f7_H1xQ", null, "25053PCD1G")?.name)
        assertEquals("H1xQ", DeviceLensProfiles.photoLens(
            "0", "virtual:dp_poco_f7_H1xQ", null, "unknown", "onyx")?.name)
        assertEquals(2, DeviceLensProfiles.photoLens(
            "0", "virtual:dp_poco_f7_H1xQ", null, "25053PCD1G")?.photo?.block)
    }

    /** Probe run of 2026-12-24: 50 MP on 2, 3, 4 and 5, and the phone's own 64 / 1023 fit the photos. */
    @Test fun xiaomi13UltraTakes50MpOnEveryRearLens() {
        val full = DeviceLensProfiles.matching("2304FPN6DG", "ishtar", sdk = 36).single().lenses.filter { it.photo != null }
        assertEquals(mapOf("H0.5" to "3", "H1x" to "2", "H3.2" to "4", "H5x" to "5"), full.associate { it.name to it.cameraId })
        assertTrue(full.all { it.photo!!.sessionMode == 0x9007 && it.photo!!.useCase == 0x10004L && it.photo!!.levels == null })
    }

    /** Probe 1.66, 2026-12-25: only a session of its own that names 10 fps gave the ultra-wide's 50 MP picture. */
    @Test fun xiaomi15WidePhotoNamesItsSlowRate() {
        val lenses = DeviceLensProfiles.matching("24129PN74G", "dada").single().lenses
        val wide = lenses.single { it.name == "H14" }
        val photo = wide.photo!!
        assertTrue(photo.separateSession && photo.slowFps == 10 && photo.block == 2 && wide.rawPreviewFps == 0)
        assertEquals(0, lenses.single { it.name == "H23" }.photo!!.slowFps)
        val recipe = mapOf("k" to LensRecipe(photo = photo))
        assertEquals(10, LensRecipe.parse(LensRecipe.toJson(recipe), strict = true)!!.getValue("k").photo!!.slowFps)
    }

    /** Probe 1.70, 2026-12-25: cameras 2, 3 and 4 refused every session with RAW alone. */
    @Test fun xiaomi15RunsASmallStreamBesideRaw() {
        val lenses = DeviceLensProfiles.matching("24129PN74G", "dada").single().lenses
        // Fixed focus: a running preview hangs beside these two photos.
        val idle = lenses.filter { it.photo?.idleStream != null }
        assertEquals(setOf("H14", "H32"), idle.map { it.name }.toSet())
        assertTrue(idle.all { it.photo!!.preview == null && !it.photo!!.plainPreview && it.photo!!.idleStream!!.width == 640 })
        assertTrue(lenses.filter { it.name == "H23" || it.name == "H59" }.all { it.photo!!.preview != null })
        assertEquals(setOf("14mm", "H14", "23mm", "H23", "H59"), lenses.filter { it.companion != null }.map { it.name }.toSet())
        assertTrue(lenses.filter { it.cameraId in setOf("2", "3", "4") }.all { it.companion != null })
        assertTrue(lenses.mapNotNull { it.photo }.all { it.separateSession })
        assertEquals(0x80103L, lenses.single { it.name == "H59" }.photo!!.useCase)
    }

    /** 3.0.0: photos of the D lenses timed out; their modes also stop at a lower ISO than the camera lists. */
    @Test
    fun xiaomi17UltraDualGainLensesAskForPhotosLikeTheViewfinder() {
        val model = "25128PNA1C"
        fun key(name: String) = VirtualLens.settingsKeyOf("dp_xiaomi_17_ultra_$name")
        for ((name, id, iso) in listOf(Triple("0.6D", "3", 500), Triple("1xD", "2", 797), Triple("4.3D", "4", 320), Triple("SELFD", "1", 797))) {
            assertEquals(name, iso, DeviceLensProfiles.isoMax(id, key(name), model))
            assertTrue(name, DeviceLensProfiles.photoLikeView(id, key(name), model))
        }
        for ((name, id) in listOf("H1x" to "2", "1xIZ" to "2", "H4.3" to "4")) {
            assertNull(name, DeviceLensProfiles.isoMax(id, key(name), model))
            assertFalse(name, DeviceLensProfiles.photoLikeView(id, key(name), model))
        }
        assertNull(DeviceLensProfiles.isoMax("2", "2", model))
        assertNull(DeviceLensProfiles.isoMax("2", key("1xD"), "SM-S938B"))
    }

    /** The DCG mode is 2560 rows high in a 3072 row buffer. */
    @Test fun xiaomi15DcgPhotoLeavesTheEmptyRowsOut() {
        val photo = DeviceLensProfiles.matching("24129PN74G", "dada").single().lenses.single { it.name == "D23" }.photo!!
        assertEquals(0x9203, photo.sessionMode); assertEquals(10, photo.megapixels)
        assertEquals(4096 to 2560, FullSizeRaw.cropSize(photo.width, photo.height, 4096, 3072, photo.rows))
        assertEquals(4096 to 3072, FullSizeRaw.cropSize(4096, 3072, 4096, 3072))
        val recipe = mapOf("k" to LensRecipe(photo = photo))
        assertEquals(recipe, LensRecipe.parse(LensRecipe.toJson(recipe), strict = true))
    }

    /** Probe run 20261224_134019: camera 2 dies in the 14 Ultra session, and its photos have other levels than its viewfinder. */
    @Test fun xiaomi14TakesTheRouteThatWorkedOnEachLens() {
        val lenses = DeviceLensProfiles.matching("23127PN0CG", "houji").single().lenses.associateBy { it.name }
        val main = lenses.getValue("H1x").photo!!
        assertEquals(0, main.sessionMode); assertEquals(0x80103L, main.useCase); assertEquals(64 to 1023, main.levels)
        for ((name, size) in listOf("H0.6" to (8160 to 6144), "H3.2" to (8160 to 6144), "H32" to (6528 to 4896))) {
            val p = lenses.getValue(name).photo!!
            assertEquals(0x9007, p.sessionMode); assertEquals(size, p.width to p.height); assertNull(p.levels)
        }
        assertTrue(DeviceLensProfiles.matching("Redmi K30 Pro", "lmi").isEmpty())
    }

    @Test fun xiaomi13UltraHasTheSwitchWithoutTheMode() {
        assertTrue(XiaomiUltraRaw50.supported("ishtar"))
        assertEquals(0, XiaomiUltraRaw50.sessionMode(0, "ishtar"))
        assertEquals(0, XiaomiUltraRaw50.sessionMode(XiaomiUltraRaw50.SESSION_MODE, "ishtar"))
        assertEquals(36890, XiaomiUltraRaw50.sessionMode(0, "aurora"))
        assertFalse(XiaomiUltraRaw50.supported("husky"))
    }

    @Test fun pocoF7UsesNoSessionModeRowKeyInstead() {
        assertTrue(XiaomiUltraRaw50.isPocoF7("onyx"))
        assertTrue(XiaomiUltraRaw50.isPocoF7("ONYX"))
        assertFalse(XiaomiUltraRaw50.isPocoF7("aurora"))
        assertTrue(XiaomiUltraRaw50.supported("onyx"))
        // PhotonCamera/rawr Xiaomi recipe: operating mode 0, sensor-mode row per still.
        // A stale 36890 from an earlier profile build is stripped like the 13 Ultra's.
        assertEquals(0, XiaomiUltraRaw50.sessionMode(0, "onyx"))
        assertEquals(0, XiaomiUltraRaw50.sessionMode(XiaomiUltraRaw50.SESSION_MODE, "onyx"))
        assertEquals(0, XiaomiUltraRaw50.withoutUltraMode(XiaomiUltraRaw50.SESSION_MODE, "onyx"))
        assertTrue(XiaomiUltraRaw50.requiresSessionMode("aurora"))
        assertFalse(XiaomiUltraRaw50.requiresSessionMode("onyx"))
        assertFalse(XiaomiUltraRaw50.requiresSessionMode("ishtar"))
        assertEquals(36890, XiaomiUltraRaw50.SESSION_MODE)
    }

    @Test fun rawrXiaomiProfilesAreValid() {
        for ((model, device, id) in listOf(
            Triple("25128PNA1G", "nezha", "xiaomi_17_ultra"),
            Triple("25010PN30G", "xuanyuan", "xiaomi_15_ultra"),
            Triple("24129PN74G", "dada", "xiaomi_15"),
            Triple("24030PN60G", "aurora", "xiaomi_14_ultra"),
            Triple("2304FPN6DG", "ishtar", "xiaomi_13_ultra"),
            Triple("23127PN0CG", "houji", "xiaomi_14"),
            Triple("Redmi K30 Pro Zoom Edition", "lmipro", "redmi_k30_pro_zoom"),
            Triple("NX713J", "PQ82A02", "nubia_nx713j"),
            Triple("NX721J", "PQ83A01", "nubia_z60_ultra"),
            Triple("2602DPT53G", "chagall", "xiaomi_17t"),
        )) {
            val profile = DeviceLensProfiles.matching(model, device).single()
            assertEquals(id, profile.id)
            val names = profile.lenses.map { it.name }
            assertEquals(names.size, names.toSet().size)
            assertTrue(names.all { it.length <= 5 })
            profile.lenses.forEach { lens ->
                VendorKeyProfile(lens.entries).validate()
                lens.photo?.scoped(VendorKeyScope.REQUEST)?.validate()
            }
        }
        val tele = DeviceLensProfiles.photoLens("4", "dp_xiaomi_17_ultra_F4.3".let(VirtualLens::settingsKeyOf),
            null, "25128PNA1G", "nezha")
        assertEquals(4, tele?.photo?.block)
        assertEquals("F1x", DeviceLensProfiles.photoLens("2", VirtualLens.settingsKeyOf("dp_oppo_x9u_standard_F1x"),
            null, "CPH2841")?.name)
    }

    @Test fun xiaomi15UltraTakesFullSizePhotosOnEveryLens() {
        val photos = DeviceLensProfiles.matching("25010PN30G", "xuanyuan").single().lenses.filter { it.photo != null }
        assertEquals(mapOf("H23" to "2", "H14" to "3", "H69" to "4", "H32" to "1", "D23" to "2", "F95" to "5", "F95Q" to "5"), photos.associate { it.name to it.cameraId })
        assertEquals(listOf("H32"), photos.filter { l -> l.photo!!.stillEntries.any { it.name == "xiaomi.remosaic.enabled" } }.map { it.name })
        val dcg = photos.single { it.name == "D23" }.photo!!
        // The session type goes with the mode on the requests alone: as a session key it is not known to work.
        assertEquals(Triple(0x9203, 2560, 1023 to 16383), Triple(dcg.sessionMode, dcg.rows, dcg.levels))
        assertEquals(listOf(VendorKeyScope.REQUEST to "24"), dcg.stillEntries.map { it.scope to it.value })
        for (tele in photos.filter { it.name.startsWith("F95") }) {
            assertTrue(tele.photo!!.cornerHalf)
            assertEquals(50, tele.photo!!.megapixels)
            assertEquals(8160 to 6144, FullSizeRaw.cropSize(16320, 12288, 4080, 3072, cornerHalf = true))
        }
        assertEquals(6528 to 4896, photos.single { it.name == "H32" }.photo!!.let { it.width to it.height })
    }

    @Test fun reportedLensesAreExperimentalUntilTheyWork() {
        fun lens(model: String, device: String?, name: String) = DeviceLensProfiles.matching(model, device).single().lenses.single { it.name == name }
        lens("2304FPN6DG", "ishtar", "f4").let { l ->
            assertEquals("0", l.cameraId)
            assertEquals(setOf("4.0"), l.entries.filter { it.name == "com.xiaomi.lens.aperture" || it.name.endsWith("initAperture") }.map { it.value }.toSet())
            assertTrue(ExperimentalLenses.special(l))
        }
        // The 14 Ultra took the same settings and changed nothing (2026-12-26).
        assertTrue(DeviceLensProfiles.matching("24030PN60G", "aurora").single().lenses.none { it.name.startsWith("f") })
        for ((name, camera, mode) in listOf(Triple("Z28", "4", 21), Triple("Z70", "3", 10))) lens("V2562", null, name).let { l ->
            assertEquals(camera to listOf(DeviceLensProfiles.FORCE_MODE to mode), l.cameraId to l.sessionKeys)
            assertTrue(l.quad && l.quadCheck && ExperimentalLenses.special(l))
        }
    }

    @Test fun xiaomi14UltraModesGoThroughCamera0AndPhotosOpenTheSensorDirectly() {
        val lenses = DeviceLensProfiles.matching("24030PN60G", "aurora", sdk = 37).single().lenses
        // Beside RAW alone these cameras do not focus; camera 0 does.
        assertTrue(lenses.all { (it.companion?.running == true) == (it.cameraId != "0") })
        // Before HyperOS 4 the earlier way stays beside the new one.
        val older = DeviceLensProfiles.matching("24030PN60G", "aurora", sdk = 36).single().lenses
        assertEquals(lenses, older.filter { it.maxSdk > 36 })
        assertEquals(listOf("H0.5B", "H1xB", "H3.2B", "H5xB"), older.filter { it.maxSdk == 36 }.map { it.name })
        assertTrue(older.filter { it.maxSdk == 36 }.all { it.photo!!.sessionMode == 0 && it.photo!!.binnedGuard })
        fun mode(l: DeviceLensProfiles.Lens) = l.entries.firstOrNull { it.name == VendorSensorModePolicy.CURRENT_MODE }?.value
        assertEquals(mapOf("1xD" to "7", "1xD+" to "23", "2x" to "6", "10x" to "3"),
            lenses.filter { mode(it) != null }.associate { it.name to mode(it) })
        assertTrue(lenses.filter { mode(it) != null }.all { it.cameraId == if (it.name == "10x") "5" else "0" })
        val full = lenses.filter { it.photo != null }
        assertEquals(setOf("2", "3", "4", "5"), full.map { it.cameraId }.toSet())
        assertTrue(full.all { it.photo!!.separateSession && it.photo!!.preview == null && it.photo!!.vendorUsage })
        // The only way that filled the whole picture on HyperOS 4; the phone names 10-bit levels for these 14-bit photos.
        assertTrue(full.all { it.photo!!.sessionMode == 0x9007 && it.photo!!.useCase == 0x10004L && it.photo!!.levels == 1024 to 16383 })
        // The plain lenses keep their own settings: no vendor keys, no photo stream.
        assertTrue(listOf("0.5x", "1x", "3.2x", "5x").all { n -> lenses.first { it.name == n }.let { it.photo == null && it.entries.isEmpty() } })
    }

    @Test fun xiaomi17TOpensItsFourSensorsDirectly() {
        val lenses = DeviceLensProfiles.matching("2602DPT53G", "chagall").single().lenses
        assertEquals(mapOf("0.6x" to "3", "1x" to "2", "5x" to "4", "SELF" to "1"), lenses.associate { it.name to it.cameraId })
        assertTrue(lenses.all { it.photo == null && it.entries.isEmpty() })
    }

    /** Probe run 20261224_171541: mode 11 fills codes 256..4095 only in 16:9; the 4:3 modes stop the camera service. */
    @Test fun s24UltraTakes12BitPhotosInTheSizeThatWorked() {
        val model = "SM-S928B"
        val profile = DeviceLensProfiles.resolve(DeviceLensProfiles.matching(model, "e3q", exynos = false).single()) {
            it in setOf("0", "1", "0/2", "0/5", "0/6", "0/7") }
        assertEquals("1", profile.lenses.single { it.name == "SELF" }.cameraId)
        val deep = DeviceLensProfiles.plan(profile).filter { it.first.name.endsWith("D") }
        assertEquals(listOf("0" to "virtual:dp_samsung_s24_ultra_1xD", "0/7" to "virtual:dp_samsung_s24_ultra_5xD"),
            deep.map { (lens, key) -> lens.cameraId to key })
        deep.forEach { (lens, key) ->
            assertEquals("4000x2252", lens.rawSize)
            assertEquals(256.0 to 4095.0, lens.black to lens.white)
            assertEquals(listOf("11", "11"), lens.entries.map { it.value })
            assertEquals(setOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST), lens.entries.map { it.scope }.toSet())
            assertTrue(DeviceLensProfiles.unlistedSize(lens.cameraId, key, model))
        }
        assertFalse(DeviceLensProfiles.unlistedSize("0", "0", model))
        // 60 fps in photos and in video: mode and levels agree in both.
        val fast = DeviceLensProfiles.plan(profile).filter { it.first.video != null }
        assertEquals(mapOf("1xD" to ("0" to 11), "3x60" to ("0/6" to 9), "5x60" to ("0/7" to 13)),
            fast.associate { (lens, _) -> lens.name to (lens.cameraId to lens.video!!.mode) })
        // Where the hidden 52 and 54 open too (Android 17, Samsung app name), they refuse these modes: 0/6 and 0/7 stay.
        val hidden = DeviceLensProfiles.resolve(DeviceLensProfiles.matching(model, "e3q", exynos = false).single()) { true }.lenses.associateBy { it.name }
        assertEquals(listOf("0/7", "0/6", "0/7"), listOf("5xD", "3x60", "5x60").map { hidden.getValue(it).cameraId })
        assertEquals("52", hidden.getValue("3x").cameraId)
        fast.forEach { (lens, key) ->
            val video = DeviceLensProfiles.videoMode(lens.cameraId, key, model)!!
            assertEquals(lens.video, video)
            assertTrue(video.direct && video.fps == 60 && lens.rawPreviewFps == 60)
            assertEquals(lens.rawSize, "${video.width}x${video.height}")
            assertEquals(lens.black to lens.white, video.black.toDouble() to video.white.toDouble())
            assertEquals(setOf("${video.mode}"), lens.entries.map { it.value }.toSet())
            SensorVideoMode.refused += video
            try { assertNull(DeviceLensProfiles.videoMode(lens.cameraId, key, model)) } finally { SensorVideoMode.refused -= video }
        }
        assertEquals(listOf(40 to 404, 0 to 374, 40 to 404), fast.map { (lens, _) -> lens.video!!.let { it.sensorLeft to it.sensorTop } })
        assertNull(DeviceLensProfiles.videoMode("0", "0", model))
        // No other profile lens may ask for an unlisted size on the camera's own settings.
        DeviceLensProfiles.all.flatMap(DeviceLensProfiles::plan).filter { it.first.unlistedSize }
            .forEach { (lens, key) -> assertTrue(lens.name, key != lens.cameraId) }
    }

    /** Probe run 20261224_125156: only the main camera's last 72 rows are zeros. */
    @Test fun vivoX200ProCutsTheEmptyRowsOfItsMainCamera() {
        val model = "V2413"
        val lenses = DeviceLensProfiles.matching(model, null).single().lenses
        assertEquals(mapOf("UW" to "4", "1x" to "2", "3.7x" to "3"), lenses.associate { it.name to it.cameraId })
        assertEquals(listOf(0, 3000, 0), listOf("4", "2", "3").map { DeviceLensProfiles.validRows(it, it, model) })
        assertEquals(0, DeviceLensProfiles.validRows("2", "2", "V2454A"))
        val recipe = DeviceLensProfiles.recipe("2", "2", model, null)!!
        assertEquals(mapOf("2" to recipe), LensRecipe.parse(LensRecipe.toJson(mapOf("2" to recipe)), strict = true))
        assertEquals(3000, recipe.rows)
        assertNull(DeviceLensProfiles.recipe("3", "3", model, null))
    }

    /** RawLens check 20261225_182135: codes to 4095 on the ultra-wide's D mode; the 200 MP session crashes Android 17's camera service. */
    @Test fun xiaomi17UltraAfterItsCheck() {
        fun lenses(sdk: Int) = DeviceLensProfiles.matching("25128PNA1C", "nezha", sdk = sdk).single().lenses
        assertEquals(256.0 to 4095.0, lenses(37).single { it.name == "0.6D" }.let { it.black to it.white })
        assertEquals(listOf("F4.3"), lenses(36).map { it.name } - lenses(37).map { it.name }.toSet())
    }

    /** Probe run 20261225_175417. */
    @Test fun sharpTakesItsFullSizePhotoAndroidsOwnWay() {
        val lenses = DeviceLensProfiles.matching("SH-51D", "SH-51D").single().lenses
        assertEquals(mapOf("1x" to "0", "H1x" to "0"), lenses.associate { it.name to it.cameraId })
        // Beside RAW alone the phone's exposure stands still at 269 us, ISO 50.
        assertTrue(lenses.all { it.companion?.running == true })
        val recipe = lenses.single { it.name == "H1x" }.let { LensRecipe(photo = it.photo, companion = it.companion) }
        assertTrue(recipe.photo!!.let { it.maxResolution && it.separateSession && it.preview != null && it.stillEntries.isEmpty() })
        assertEquals(mapOf("x" to recipe), LensRecipe.parse(LensRecipe.toJson(mapOf("x" to recipe)), strict = true))
    }

    /** The three 50 MP photos as the lens profile ZIP of the tester's run holds them. */
    @Test fun vivoX100ProHasTheLensesTheProbeFound() {
        val lenses = DeviceLensProfiles.matching("V2324A").single().lenses
        assertEquals(listOf("0.6x" to "4", "1x" to "2", "4.3x" to "3", "H0.6" to "4", "H1x" to "2", "H4.3x" to "3"), lenses.map { it.name to it.cameraId })
        val (wide, main, tele) = lenses.mapNotNull { it.photo }
        assertTrue(listOf(wide, main, tele).all { it.separateSession && it.vivoIds && it.vendorUsage && it.onLogicalRequest && it.buffers == 2 })
        assertEquals(listOf(8160 to 6120, 8192 to 6144, 8192 to 6144), listOf(wide, main, tele).map { it.width to it.height })
        assertEquals(listOf(2, 1, 2), listOf(wide, main, tele).map { it.block })
        assertTrue(wide.preview == null && wide.stillEntries.isEmpty() && wide.leadFrame && main.preview != null && main.stillEntries.isEmpty() && main.plainPreview)
        assertEquals(listOf("3", "3", "1"), tele.stillEntries.map { it.value })
    }

    /** Probe runs 20261224_082937 and _085608: normal lenses by camera, zoom by vivo's sensor-mode key. */
    @Test fun vivoX100UltraHasTheLensesTheProbeFound() {
        for (model in listOf("V2366HA", "V2366GA")) {
            val lenses = DeviceLensProfiles.matching(model, "PD2366").single().lenses
            assertEquals(mapOf("0.6x" to "3", "1x" to "0", "2x" to "0", "3.7x" to "4", "7.4x" to "4", "SELF" to "1"),
                lenses.filter { it.photo == null }.associate { it.name to it.cameraId })
            for ((name, mode) in mapOf("2x" to "12", "7.4x" to "5"))
                assertEquals(name, VendorKeyScope.entries.map { Triple(DeviceLensProfiles.FORCE_MODE, it, mode) },
                    lenses.single { it.name == name }.entries.map { Triple(it.name, it.scope, it.value) })
            assertEquals(setOf("2x", "7.4x"), lenses.filter { it.quad && it.quadCheck }.map { it.name }.toSet())
            // Check 1.91: beside RAW alone the exposure stood still and these six came out white; the photo lenses measured the light.
            assertTrue(lenses.all { (it.companion?.running == true) == (it.photo == null) })
            val photos = lenses.filter { it.photo != null }.associateBy { it.name }
            assertEquals(setOf("2x", "7.4x") + photos.keys, lenses.filter(ExperimentalLenses::special).map { it.name }.toSet())
            // The recipe of probe run 20261226_104031, camera and sensor mode by lens.
            assertEquals(mapOf("H0.6" to "3/0", "H1x" to "0/0", "H3.7" to "4/14", "HSELF" to "1/0", "D1x" to "0/19"),
                photos.mapValues { (_, l) -> "${l.cameraId}/${l.photo!!.stillEntries.map { it.value }.toSet().single()}" })
            assertTrue(photos.values.all { it.photo!!.let { p -> p.vivoIds && p.vendorUsage && p.leadFrame && p.separateSession && !p.vivoStill } })
            assertEquals(setOf("HSELF"), photos.values.filter { it.photo!!.block == 2 }.map { it.name }.toSet())
            assertEquals(1023 to 16368, photos.getValue("D1x").photo!!.levels)
        }
    }

    @Test fun nord2OpensItsUltraWideAsAnAppThePhoneTrusts() {
        val profile = DeviceLensProfiles.matching("DN2103", "OP515BL1").single()
        assertEquals(mapOf("0.6x" to "2", "1x" to "0", "SELF" to "1"), profile.lenses.associate { it.name to it.cameraId })
        assertEquals("com.ss.android.ugc.aweme", profile.callerPackage)
    }

    @Test fun s26UltraHasThe60FpsUltraWideTheProbeFound() {
        val lens = DeviceLensProfiles.matching("SM-S9480", "m3q").single().lenses.single { it.name == "UW60" }
        assertEquals(Triple("2", "4080x3060", 60), Triple(lens.cameraId, lens.rawSize, lens.rawPreviewFps))
        assertEquals(VendorKeyScope.entries.toSet(), lens.entries.filter { it.name == VendorSensorModePolicy.CURRENT_MODE && it.value == "0" }.map { it.scope }.toSet())
    }

    @Test fun onePlus13UsesTheRoutesTheProbeProved() {
        val lenses = DeviceLensProfiles.matching("CPH2653", "OP5D55L1").single().lenses.associateBy { it.name }
        fun List<VendorKeyEntry>.mode(scope: VendorKeyScope) = single { it.name == OppoNativeFullRes.MODE_KEY && it.scope == scope }.value
        mapOf("2x" to "19", "6x" to "17", "0.6D" to "3").forEach { (name, mode) ->
            val entries = lenses.getValue(name).entries
            assertEquals(name, mode, entries.mode(VendorKeyScope.SESSION))
            assertEquals(name, mode, entries.mode(VendorKeyScope.REQUEST))
            assertTrue(name, entries.any { it.name == "com.oplus.is.sdk.camera.package" && it.scope == VendorKeyScope.SESSION })
        }
        assertEquals(256.0 to 4095.0, lenses.getValue("0.6D").let { it.black to it.white })
        mapOf("H1x" to 50, "HSELF" to 32).forEach { (name, megapixels) ->
            val photo = lenses.getValue(name).photo!!
            assertEquals(name, megapixels, photo.megapixels)
            assertTrue(name, photo.separateSession && photo.vendorUsage && photo.preview != null && photo.stillEntries.isEmpty())
        }
        mapOf("H0.6" to ("0" to 1), "H3x" to ("16" to 2)).forEach { (name, want) ->
            val photo = lenses.getValue(name).photo!!
            assertEquals(name, want, photo.stillEntries.mode(VendorKeyScope.REQUEST) to photo.block)
            assertTrue(name, photo.preview == null && photo.leadFrame)
        }
        assertEquals(setOf("UW60", "1x60", "3x60"), lenses.values.filter { it.rawPreviewFps == 60 }.map { it.name }.toSet())
    }

    @Test fun realme14ProPlusShowsItsHiddenLenses() {
        val profile = DeviceLensProfiles.matching("RMX5051", "RE6079L1").single()
        val lenses = profile.lenses.associateBy { it.name }
        assertEquals("com.meitu.meiyancamera", profile.callerPackage)
        assertEquals(mapOf("16mm" to "2", "24mm" to "0", "73mm" to "3", "SELF" to "1"), listOf("16mm", "24mm", "73mm", "SELF").associateWith { lenses.getValue(it).cameraId })
        for ((name, camera) in mapOf("48mm" to "0", "146mm" to "3")) {
            assertEquals(name, camera, lenses.getValue(name).cameraId)
            assertEquals(name, setOf("2"), lenses.getValue(name).entries.filter { it.name == OppoNativeFullRes.MODE_KEY }.map { it.value }.toSet())
        }
        // Without the small preview beside it the photo fills only a quarter.
        for (name in listOf("H24", "H73", "HSELF")) assertEquals(name, 640, lenses.getValue(name).photo?.preview?.width)
        assertEquals(6528 to 4896, lenses.getValue("HSELF").photo!!.let { it.width to it.height })
    }

    @Test fun honorMagic8ProZoomsInTheSensor() {
        val lenses = DeviceLensProfiles.matching("BKQ-AN10", "HNBKQ").single().lenses.associateBy { it.name }
        mapOf("46mm" to ("2" to "3"), "170mm" to ("5" to "3"), "340mm" to ("5" to "5")).forEach { (name, want) ->
            val lens = lenses.getValue(name)
            val modes = lens.entries.filter { it.name == VendorSensorModePolicy.CURRENT_MODE }
            assertEquals(name, want.first, lens.cameraId)
            assertEquals(name, VendorKeyScope.entries.toSet(), modes.map { it.scope }.toSet())
            assertEquals(name, setOf(want.second), modes.map { it.value }.toSet())
            assertEquals(name, want.second == "3", lens.quad)
        }
        // The phone names 256 there, which would turn the picture black.
        assertEquals(64.0 to 1023.0, lenses.getValue("46mm").let { it.black to it.white })
        assertTrue(lenses.values.none { it.photo != null })
    }

    @Test fun vivoX300ProFrontTakesTheProvenRoute() {
        val lenses = DeviceLensProfiles.matching("V2502A").single().lenses
        val front = lenses.filter { it.cameraId == "1" }
        assertEquals(listOf("SELF", "HSELF"), front.map { it.name })
        assertNull(front[0].photo)
        val photo = front[1].photo!!
        assertEquals(Triple(8160, 6144, 2), Triple(photo.width, photo.height, photo.block))
        assertEquals(50, photo.megapixels)
        assertTrue(photo.separateSession && photo.vendorUsage && photo.vivoIds && photo.sessionKeyNames.isEmpty() && photo.stillEntries.isEmpty())
    }

    @Test fun motorolaSignatureNeverSendsTheSwitchThatBreaksFullSize() {
        val lenses = DeviceLensProfiles.matching("motorola signature", "vantage").single().lenses
        assertTrue(lenses.none { l -> l.name == "6x" || (l.entries + l.photo?.stillEntries.orEmpty()).any { "in_sensor_crop" in it.name } })
        assertTrue(lenses.map { it.name }.containsAll(listOf("48MP", "H3x", "2x")))
    }

    @Test fun motorolaSignatureRecordsTheWholeSensorIn14Bit() {
        val profile = DeviceLensProfiles.matching("motorola signature", "vantage").single()
        val (lens, key) = DeviceLensProfiles.plan(profile).single { it.first.name == "VF1x" }
        val video = DeviceLensProfiles.videoMode("2", key, "motorola signature")!!
        assertEquals(lens.video, video)
        assertTrue(video.packed && !video.direct && video.partners == setOf(3))
        assertEquals(listOf(4000, 3000, 3000, 30, 4, 64, 15408), listOf(video.width, video.height, video.rows, video.fps, video.mode, video.black, video.white))
        assertEquals(0 to 0, video.sensorLeft to video.sensorTop)
    }

    /** The same requests as on the X300 Pro; main and tele have each other's width. */
    @Test fun vivoX300TakesTheX300ProsPhotosInItsOwnSizes() {
        fun photos(model: String) = DeviceLensProfiles.matching(model).single().lenses.filter { it.photo != null }.associate { it.cameraId to it.photo!! }
        val own = photos("V2515"); val pro = photos("V2502A")
        assertEquals(mapOf("1" to 8160, "2" to 8160, "3" to 8192), own.mapValues { it.value.width })
        for ((camera, photo) in own) assertEquals(pro.getValue(camera), photo.copy(width = pro.getValue(camera).width))
        val x300 = DeviceLensProfiles.matching("V2509A").single()
        assertEquals("vivo_x300", x300.id)
        assertEquals("only here the exposure got stuck", listOf("H1x"), x300.lenses.filter { it.companion?.running == true }.map { it.name })
    }

    @Test fun vivoX300ProRearPhotosAreAskedForLikeVivosOwn() {
        val lenses = DeviceLensProfiles.matching("V2502A").single().lenses.filter { it.photo?.jpegBeside == true }
        assertEquals(listOf("H1x" to "2", "H3.5x" to "3"), lenses.map { it.name to it.cameraId })
        assertEquals(listOf(100, 100, 125), listOf(null, 50, 125).map { JpegBeside.previewIso(it) })
        assertEquals(listOf(false, false, true, true), listOf(null, 317, 100, 50).map { JpegBeside.settled(it, 50) })
        // A distance asked for by number lands too near on this phone: autofocus stays on.
        assertTrue(lenses.none { it.photo!!.holdFocus })
        assertEquals(listOf(true, true, false, false, false), listOf(2 to 0, 4 to null, 2 to 1, 1 to 0, null to 0).map { (af, lens) -> JpegBeside.focused(af, lens) })
        assertEquals(listOf(8192 to 6144, 8160 to 6144), lenses.map { it.photo!!.width to it.photo.height })
        for (lens in lenses) {
            val photo = lens.photo!!
            assertTrue(ExperimentalLenses.special(lens) && photo.separateSession && photo.vivoIds && photo.block == 1 && !photo.vendorUsage)
            assertEquals(1440 to 1080, photo.preview!!.width to photo.preview!!.height)
            // Session, preview and photo carry the same keys.
            for (scope in VendorKeyScope.entries) assertEquals(8, photo.scoped(scope).entries.onEach { it.validate() }.size)
            assertEquals("2,1,0", photo.previewProfile().entries.single { it.name == "vivo.control.streamsUsage" }.value)
        }
    }

    @Test fun motorolaSignatureTakes14BitFromTheFirstQuarter() {
        val lenses = DeviceLensProfiles.matching("motorola signature", "vantage").single().lenses
        val dcg = lenses.first { it.name == "D1x" }.photo!!
        assertEquals(8000 to 6000, dcg.width to dcg.height)
        assertEquals(12, dcg.megapixels)
        // Any second stream, or no 8000x6000 output, prepares the wrong pair of sensor modes and the key crashes the HAL.
        assertTrue(dcg.separateSession && dcg.preview == null && dcg.idleStream == null && dcg.sessionMode == 0)
        assertTrue(dcg.stillEntries.all { it.name == VendorSensorModePolicy.CURRENT_MODE && it.value == "4" })
        // The viewfinder keeps its own 10-bit levels, the photo gets those of its mode.
        assertTrue(lenses.all { it.black == null && it.white == null })
        val pinned = dcg.levelsOf(DngMetadataOverrides(blackLevels = List(4) { 60.0 }, whiteLevel = 1000.0))
        assertEquals(List(4) { 64.0 } to 15408.0, pinned.blackLevels to pinned.whiteLevel)
        val wide = lenses.first { it.name == "H1x" }.photo!!
        assertEquals(0xa0000, wide.sessionMode)
        assertTrue(wide.preview!!.videoEncode && wide.levels == null)
        val plain = DngMetadataOverrides()
        assertEquals(plain, wide.levelsOf(plain))
        val full = lenses.first { it.name == "48MP" }.photo!!
        val tele = lenses.first { it.name == "H3x" }.photo!!
        assertEquals(listOf(8000 to 6000, 8192 to 6144), listOf(full, tele).map { it.width to it.height })
        assertEquals(listOf(36, 48, 50), listOf(wide, full, tele).map { it.megapixels })
        assertTrue(dcg.burstInSession && wide.burstInSession)
        // Motorola's key does it without root, on the photo beside a small preview; asking for the mode by number crashes.
        for (photo in listOf(full, tele)) {
            assertEquals(plain, photo.levelsOf(plain))
            assertTrue(photo.rootMode == null && photo.preview != null && photo.sessionMode == 0)
            // The preview as in the probe's lens search, the only way that always gave the full size.
            assertTrue(photo.plainPreview && photo.previewProfile().entries.isEmpty())
            assertTrue(photo.stillEntries.any { it.name.endsWith("do_remosaic") && it.scope == VendorKeyScope.REQUEST })
            assertTrue(photo.stillEntries.none { it.name == VendorSensorModePolicy.CURRENT_MODE })
        }
        assertTrue(DeviceLensProfiles.all.flatMap { it.lenses }.none { it.photo?.rootMode != null })
        assertTrue(RootedPhoto.rightMode("0", 0) && RootedPhoto.rightMode(null, 0) && !RootedPhoto.rightMode("1", 0))
        val sums = LensPhoto(16320, 12288, separateSession = true, block = 4).levelsOf(plain)
        assertEquals(List(4) { 256.0 } to 4092.0, sums.blackLevels to sums.whiteLevel)
        // The plain lenses come first, so they keep their camera's own settings.
        assertEquals(setOf("1", "2", "3", "5"), DeviceLensProfiles.plan(DeviceLensProfiles.all.first { it.id == "motorola_signature" })
            .filter { (lens, key) -> key == lens.cameraId && lens.photo == null && lens.entries.isEmpty() }.map { it.second }.toSet())
    }

    @Test fun motorolaSignatureRecords14BitInALensOfItsOwn() {
        val profile = DeviceLensProfiles.matching("motorola signature", "vantage").single()
        val (lens, key) = DeviceLensProfiles.plan(profile).single { it.first.name == "V1x" }
        val mode = lens.video!!
        assertEquals(Triple(8, 60, setOf(7)), Triple(mode.mode, mode.fps, mode.partners))
        assertEquals(374, mode.sensorTop)
        // Viewfinder and photos stay in the normal mode, so nothing of the video mode may leak into them.
        assertTrue(lens.entries.isEmpty() && lens.photo == null && lens.black == null && lens.rawPreviewFps == 0 && key != "2")
        assertEquals(mode, DeviceLensProfiles.videoMode("2", key, "motorola signature"))
        assertEquals(null, DeviceLensProfiles.videoMode("2", "2", "motorola signature"))
        for (crop in VideoCrop.entries) {
            val raw = crop.resolve(mode.width, mode.rows)
            val encoded = EncodedVideoLadder.encodedVideoCrop(mode.width, mode.rows, crop)
            assertTrue(crop.name, raw.top + raw.height <= mode.rows && encoded.top + encoded.height <= mode.rows)
        }
    }

    @Test fun cropPixelsAreDecidedByThreeEqualReadings() {
        val quad = QuadCrop.Check()
        assertFalse(quad.due(10))
        assertTrue(quad.due(30))
        assertEquals(listOf(null, null, null, null, true), listOf(1, 2, 0, 2, 2).map(quad::add))
        val bayer = QuadCrop.Check()
        assertEquals(listOf(null, null, false), listOf(1, 1, 1).map(bayer::add))
    }

    @Test fun oppoX7UltraFullSizeStillsAreQuadInTheirOwnVendorSession() {
        assertEquals(listOf("oppo_x7u"), DeviceLensProfiles.matching("PHY120", null).map { it.id })
        assertEquals(listOf("oppo_x7u"), DeviceLensProfiles.matching("unknown", "OP565FL1").map { it.id })
        val x7 = DeviceLensProfiles.all.first { it.id == "oppo_x7u" }
        assertEquals("com.meitu.meiyancamera", x7.callerPackage)
        val modes = mapOf("H0.6" to 16, "H1x" to 35, "H3x" to 19, "H6x" to 17)
        val orders = mapOf("H0.6" to 0, "H1x" to 0, "H3x" to 2, "H6x" to 1)
        modes.forEach { (name, mode) ->
            val photo = x7.lenses.first { it.name == name }.photo!!
            assertTrue(photo.separateSession && photo.previewRequests && photo.cpuReadable)
            assertEquals(0x9002, photo.sessionMode)
            assertEquals(2, photo.block)
            assertEquals(orders[name], photo.colourOrder)
            assertEquals(8192 to 6144, photo.width to photo.height)
            VendorKeyScope.entries.forEach { scope ->
                val entry = photo.scoped(scope).entries.single()
                assertEquals(VendorKeyType.BYTE, entry.type)
                assertEquals("$mode", entry.value)
            }
        }
    }

    @Test fun oppoX8UltraWideAndX9UltraSessionModes() {
        val x8 = DeviceLensProfiles.all.first { it.id == "oppo_x8u" }.lenses.first { it.name == "H0.6" }
        assertEquals("3", x8.cameraId)
        assertEquals(1, x8.photo!!.block)
        assertEquals(66_666_667L, x8.photo.minFrameNs)
        assertEquals("17", x8.photo.scoped(VendorKeyScope.SESSION).entries.single().value)
        val x9 = DeviceLensProfiles.all.first { it.id == "oppo_x9u_standard" }.lenses
        x9.filter { it.name.startsWith("H") }.forEach { assertEquals(it.name, 0x8009, it.operatingMode) }
        assertEquals(1023.0, x9.first { it.name == "H3x" }.white!!, 0.0)
    }

    @Test fun oppoX9UltraMainOnLogicalCameraKeepsCropsAndOisOffProfileStaysPlain() {
        val standard = DeviceLensProfiles.plan(DeviceLensProfiles.all.first { it.id == "oppo_x9u_standard" })
        val keys = standard.associate { (lens, key) -> lens.name to key }
        assertEquals("2", keys["1x"])
        assertEquals("0", keys["1x L"])
        val crop = VirtualLens.settingsKeyOf("dp_oppo_x9u_standard_2x")
        assertEquals(crop, keys["2x"])
        assertEquals("2x", DeviceLensProfiles.quadLens("2", crop, "CPH2841")?.name)

        val plain = DeviceLensProfiles.plan(DeviceLensProfiles.all.first { it.id == "oppo_x9u_no_ois" })
        assertEquals(listOf("3", "2", "4", "5"), plain.map { it.second })
        plain.forEach { (lens, key) ->
            assertEquals(lens.name, null, DeviceLensProfiles.quadLens(lens.cameraId, key, "CPH2841"))
            assertEquals(lens.name, null, DeviceLensProfiles.photoLens(lens.cameraId, key, null, "CPH2841"))
            assertEquals(lens.name, if (lens.name == "0.6x") emptyList() else listOf("0"), lens.entries.map { it.value })
            lens.entries.forEach { it.validate() }
        }
    }

    @Test fun onlyTheFindX9UltraDevelopsProgramAtHalfTheMeter() {
        for (model in listOf("CPH2841", "PMA110", "PMA120"))
            assertEquals(model, 0.5f, DeviceLensProfiles.programMeterStrength(model), 0f)
        for (model in listOf("V2454DA", "PKJ110", "PHY110", "SM-S948B", "unknown", null))
            assertEquals("$model", 1f, DeviceLensProfiles.programMeterStrength(model), 0f)
    }

    @Test fun oppoX9UltraProgramExposureMatchesTheLenses() {
        for (id in listOf("oppo_x9u_standard", "oppo_x9u_no_ois")) {
            val lenses = DeviceLensProfiles.all.first { it.id == id }.lenses
            lenses.forEach {
                val program = it.program!!.validated()
                assertEquals(it.name, if (it.cameraId in setOf("3", "5")) -0.20f else -0.55f, program.evBias, 0f)
                assertEquals(it.name, program, ProgramAeProfile.fromJson(program.toJson()))
            }
            assertEquals(listOf("0.6x", "1x", "3x", "10x"),
                lenses.filter { it.program!!.shutterMaxNanos == 66_666_666L }.map { it.name.removeSuffix(" S") })
        }
        assertTrue(DeviceLensProfiles.seedsProgram(null))
        assertTrue(DeviceLensProfiles.seedsProgram(ProgramAeProfile.NEW_LENS))
        assertTrue(!DeviceLensProfiles.seedsProgram(ProgramAeProfile.NEW_LENS.copy(evBias = 0.3f)))
    }

    /** Only 48MP and H3x are blocked by Motorola's own camera; H1x, which the message recommends, is not. */
    @Test fun onlyTheMotorolaRemosaicLensesNeedARestart() {
        val lenses = DeviceLensProfiles.matching("motorola signature", "vantage").single().lenses
        assertEquals(listOf("48MP", "H3x"), lenses.filter { DeviceLensProfiles.blockedUntilRestart(it.photo) }.map { it.name })
        assertTrue(lenses.any { it.name == "H1x" })
        assertFalse(DeviceLensProfiles.blockedUntilRestart(null))
    }
}
