// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class DeviceLensProfilesTest {
    @Test fun matchesByModelOnly() {
        assertEquals(listOf("vivo_x300_ultra"), DeviceLensProfiles.matching("V2562").map { it.id })
        assertEquals(listOf("oppo_x9u_standard"), DeviceLensProfiles.matching(" CPH2841 ").map { it.id })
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
        assertEquals(setOf("H14", "H35", "H85"), photos.filterValues { it.live }.keys)
        // The separate session stays as the fallback, and the live session gets no session keys.
        assertTrue(photos.values.all { it.separateSession && it.sessionKeyNames.isEmpty() })
        assertTrue(DeviceLensProfiles.templateOis("V2454DA") && DeviceLensProfiles.previewIntent("V2454DA"))
        assertFalse(DeviceLensProfiles.templateOis("CPH2841"))
        assertFalse(DeviceLensProfiles.matching("SM-S948B").single().lenses.any { it.photo?.live == true })
    }

    @Test fun s26UltraFullSizeLensesUseTheirOwnPhotoSession() {
        val model = "SM-S948B"
        val prefix = "virtual:dp_samsung_s26_ultra_"
        assertEquals("H0.6", DeviceLensProfiles.photoLens("20/58", "${prefix}H0.6", null, model)?.name)
        assertEquals("H5x", DeviceLensProfiles.photoLens("20/54", "20/54", null, model)?.name)
        assertNull(DeviceLensProfiles.photoLens("20/58", "20/58", null, model))
        val main = DeviceLensProfiles.photoLens("0", "${prefix}H1x", null, model)!!.photo!!
        assertTrue(main.separateSession && main.preview != null)
        // streamType is a request key only; the viewfinder session gets none of them.
        assertEquals(3, main.scoped(VendorKeyScope.SESSION).entries.size)
        assertEquals(4, main.scoped(VendorKeyScope.REQUEST).entries.size)
        assertTrue(main.profile().entries.isEmpty())
        assertEquals(1920, DeviceLensProfiles.companion("20/58", model)?.width)
        assertNull(DeviceLensProfiles.companion("0", model))
        assertNull(DeviceLensProfiles.companion("20/58", "Pixel 9"))
        // A quarter-full buffer is checked on the copy: the size must survive the crop.
        assertEquals(8160 to 6120, FullSizeRaw.cropSize(8160, 6120, 4080, 3060))
    }

    @Test fun fullSizeCropDropsTheBuffersPadding() {
        assertEquals(8160 to 6144, FullSizeRaw.cropSize(8192, 6144, 4080, 3072))
        assertEquals(16320 to 12256, FullSizeRaw.cropSize(16320, 12256, 4080, 3064))
        assertEquals(8192 to 6144, FullSizeRaw.cropSize(8192, 6144, 0, 0))
    }

    @Test fun xiaomi13UltraHasTheSwitchWithoutTheMode() {
        assertTrue(XiaomiUltraRaw50.supported("ishtar"))
        assertEquals(0, XiaomiUltraRaw50.sessionMode(0, "ishtar"))
        assertEquals(0, XiaomiUltraRaw50.sessionMode(XiaomiUltraRaw50.SESSION_MODE, "ishtar"))
        assertEquals(36890, XiaomiUltraRaw50.sessionMode(0, "aurora"))
        assertFalse(XiaomiUltraRaw50.supported("husky"))
    }
}
