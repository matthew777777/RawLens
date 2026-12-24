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
        assertEquals(setOf("H14", "H35", "Q35", "H85"), photos.filterValues { it.live }.keys)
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
            "H5x" to "0/7"), resolved.lenses.associate { it.name to it.cameraId })
        // Loaded settings keys must lead back to the same lens.
        DeviceLensProfiles.plan(resolved).forEach { (lens, key) ->
            val found = DeviceLensProfiles.photoLens(lens.cameraId, key, null, model, null)
            assertEquals(lens.name.takeIf { lens.photo != null }, found?.name)
        }
        assertNull(DeviceLensProfiles.companion("0/2", "0/2", model))
        val without7 = DeviceLensProfiles.resolve(profile) { it in listed && it != "0/7" }
        assertEquals(listOf("0.6x", "1x", "3x", "H0.6", "H1x"), without7.lenses.map { it.name })
    }

    @Test fun everyGalaxyProfileIsConsistent() {
        val galaxies = DeviceLensProfiles.all.filter { it.id.startsWith("samsung_") }
        assertEquals(9, galaxies.size)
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

    @Test fun xiaomi14UltraModesGoThroughCamera0AndPhotosOpenTheSensorDirectly() {
        val lenses = DeviceLensProfiles.matching("24030PN60G", "aurora").single().lenses
        fun mode(l: DeviceLensProfiles.Lens) = l.entries.firstOrNull { it.name == VendorSensorModePolicy.CURRENT_MODE }?.value
        assertEquals(mapOf("1xD" to "7", "1xD+" to "23", "2x" to "6"),
            lenses.filter { mode(it) != null }.associate { it.name to mode(it) })
        assertTrue(lenses.filter { mode(it) != null }.all { it.cameraId == "0" })
        val full = lenses.filter { it.photo != null }
        assertEquals(setOf("2", "3", "4", "5"), full.map { it.cameraId }.toSet())
        // No repeating stream in the 50 MP session: it kills this HAL.
        assertTrue(full.all { it.photo!!.separateSession && it.photo!!.preview == null && it.photo!!.vendorUsage })
        // The plain lenses keep their own settings: no vendor keys, no photo stream.
        assertTrue(listOf("0.5x", "1x", "3.2x", "5x").all { n -> lenses.first { it.name == n }.let { it.photo == null && it.entries.isEmpty() } })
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
}
