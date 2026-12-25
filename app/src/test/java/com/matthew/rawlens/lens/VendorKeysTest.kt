// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class VendorKeysTest {
    @Test fun `explicit RAW target prefers fixed rate and never falls back to 30`() {
        val profile = VendorKeyProfile(rawPreviewFps = 60)
        assertEquals(60..60, profile.rawPreviewRange(listOf(15..60, 60..60, 30..30)))
        assertEquals(15..60, profile.rawPreviewRange(listOf(15..60, 30..30)))
        assertNull(profile.rawPreviewRange(listOf(30..30, 30..120)))
        assertNull(VendorKeyProfile().rawPreviewRange(listOf(30..30)))
    }

    @Test fun `RAW frame rate survives export and preset merge`() {
        val profile = VendorKeyProfile(rawPreviewFps = 60)
        assertFalse(profile.isEmpty())
        assertEquals(profile, VendorKeyProfile.fromJson(profile.toJson(), strict = true))
        assertEquals(60, VendorKeyProfile().mergedWith(profile).rawPreviewFps)
        assertEquals(48, VendorKeyProfile(rawPreviewFps = 48).mergedWith(profile).rawPreviewFps)
        assertEquals(0, VendorKeyProfile.fromJson("""{"v":1,"entries":[]}""").rawPreviewFps)
    }

    @Test fun `every built-in lens can be saved and read back`() {
        // The Xiaomi 15 profile asked for 10 fps, which was refused: loading it stopped the app.
        for (profile in DeviceLensProfiles.all) for (lens in profile.lenses) {
            val keys = VendorKeyProfile(lens.entries, operatingMode = lens.operatingMode, rawPreviewFps = lens.rawPreviewFps)
            runCatching { keys.validate() }.onFailure { throw AssertionError("${profile.id} ${lens.name}", it) }
            assertEquals("${profile.id} ${lens.name}", keys, VendorKeyProfile.fromJson(keys.toJson(), strict = true))
        }
    }

    @Test fun `invalid RAW frame rates are rejected on import`() {
        assertThrows(IllegalArgumentException::class.java) {
            VendorKeyProfile.fromJson("""{"v":1,"rawFps":120,"entries":[]}""", strict = true)
        }
    }

    private fun entry(
        name: String = "vivo.control.forceSensorMode",
        type: VendorKeyType = VendorKeyType.INT,
        scope: VendorKeyScope = VendorKeyScope.SESSION,
        value: String = "1",
        enabled: Boolean = true
    ) = VendorKeyEntry(name, type, scope, value, enabled)

    @Test fun `round trip keeps session and request entries per lens`() {
        val profile = VendorKeyProfile(
            listOf(
                entry(),
                VendorKeyEntry("android.sensor.blackLevelPattern", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "64, 64, 64, 64")
            )
        )
        val loaded = VendorKeyProfile.fromJson(profile.toJson())
        assertEquals(profile, loaded)
        loaded.validate()
    }

    @Test fun `scope split separates early session keys from per-request keys`() {
        val profile = VendorKeyProfile(listOf(entry(), entry("x.oppo.tag", VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "0.5")))
        assertEquals(listOf("vivo.control.forceSensorMode"), profile.sessionEntries().map { it.name })
        assertEquals(listOf("x.oppo.tag"), profile.requestEntries().map { it.name })
        assertTrue(VendorKeyProfile().sessionEntries().isEmpty())
    }

    @Test fun `disabled keys stay stored but leave the active set`() {
        val profile = VendorKeyProfile(listOf(entry(enabled = false)))
        assertFalse(profile.isEmpty())
        assertTrue(profile.activeEntries().isEmpty())
        assertEquals(profile, VendorKeyProfile.fromJson(profile.toJson()))
    }

    @Test fun `presets carry only the session DCG switch, disabled until the user opts in`() {
        val presets = VendorKeyProfile.presets()
        presets.validate()
        assertTrue(presets.activeEntries().isEmpty())
        assertEquals(1, presets.entries.size)
        val session = presets.entries.single()
        assertEquals("vivo.control.forceSensorMode", session.name)
        assertEquals(VendorKeyScope.SESSION, session.scope)
        assertEquals(1, session.parsedValue())
    }

    @Test fun `black level array parses comma and space forms`() {
        val parsed = VendorKeyEntry("a.b", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "64,64, 64 64").parsedValue() as IntArray
        assertArrayEquals(intArrayOf(64, 64, 64, 64), parsed)
    }

    @Test fun `validation rejects nameless dotless and bad values`() {
        assertFails { entry(name = "   ").validate() }
        assertFails { entry(name = "nodomain").validate() }
        assertFails { entry(name = "a b.c").validate() }
        assertFails { entry(value = "not-a-number").validate() }
        assertFails { entry(type = VendorKeyType.BYTE, scope = VendorKeyScope.REQUEST, name = "a.b", value = "999").validate() }
        assertFails { entry(type = VendorKeyType.INT_ARRAY, scope = VendorKeyScope.REQUEST, name = "a.b", value = "").validate() }
    }

    @Test fun `validation rejects duplicate names and oversized profiles`() {
        assertFails { VendorKeyProfile(listOf(entry(), entry())).validate() }
        val many = List(VendorKeyProfile.MAX_ENTRIES + 1) { entry(name = "vendor.key$it") }
        assertFails { VendorKeyProfile(many).validate() }
    }

    @Test fun `values take hex and auto detect their type`() {
        val client = "99,111,0x6D,46"
        assertEquals(VendorKeyType.BYTE_ARRAY, VendorKeyType.detect(client, VendorKeyType.BYTE, null))
        assertArrayEquals(byteArrayOf(99, 111, 109, 46), VendorKeyType.BYTE_ARRAY.parse(client) as ByteArray)
        assertEquals(255.toByte(), VendorKeyType.BYTE.parse("0xFF"))
        assertEquals(31, VendorKeyType.INT.parse("0x1f"))
        assertEquals(VendorKeyType.BYTE_ARRAY, VendorKeyType.detect("1", null, VendorKeyType.BYTE_ARRAY))
        assertEquals(VendorKeyType.STRING, VendorKeyType.detect("com.android.camera", null, VendorKeyType.BYTE_ARRAY))
        assertEquals(VendorKeyType.INT_ARRAY, VendorKeyType.detect("1,2", null, null))
        assertEquals(VendorKeyType.INT, VendorKeyType.detect("1", null, null))
        assertArrayEquals("co".toByteArray(), VendorKeyApply.bytesOf("co"))
        assertArrayEquals(byteArrayOf(1), VendorKeyApply.bytesOf(1))
    }

    @Test fun `same key may exist once per scope`() {
        val both = VendorKeyProfile(listOf(entry(), entry(scope = VendorKeyScope.REQUEST)))
        both.validate()
        assertEquals(both, VendorKeyProfile.fromJson(both.toJson(), strict = true))
        assertEquals(2, VendorKeyProfile(listOf(entry())).mergedWith(both).entries.size)
    }

    @Test fun `14 Ultra preset sends remosaic on stills without client name`() {
        val names = { p: VendorKeyProfile -> p.activeEntries().map { it.name } }
        assertTrue(XiaomiRawRequestKeys.previewKeys(true, "aurora").isEmpty())
        assertEquals(listOf("xiaomi.remosaic.enabled"), names(XiaomiRawRequestKeys.stillKeys(true, "aurora")))
    }

    @Test fun `Poco F7 preset - camera app name on preview and still, remosaic on still`() {
        val names = { p: VendorKeyProfile -> p.activeEntries().map { it.name } }
        assertEquals(listOf("com.xiaomi.sessionparams.clientName"), names(XiaomiRawRequestKeys.previewKeys(true, "onyx")))
        assertEquals(listOf("com.xiaomi.sessionparams.clientName", "xiaomi.remosaic.enabled",
            VendorSensorModePolicy.CURRENT_MODE),
            names(XiaomiRawRequestKeys.stillKeys(true, "onyx")))
    }

    @Test fun `13 Ultra names the camera app on preview and still`() {
        val names = { p: VendorKeyProfile -> p.activeEntries().map { it.name } }
        val identity = listOf("com.xiaomi.sessionparams.clientName", "xiaomi.app.module")
        assertEquals(identity, names(XiaomiRawRequestKeys.previewKeys(true, "ishtar")))
        val still = XiaomiRawRequestKeys.stillKeys(true, "ishtar")
        assertEquals(identity + listOf("xiaomi.remosaic.enabled", "xiaomi.quadcfa.enabled"), names(still))
        still.validate()
        assertArrayEquals(intArrayOf(65535), still.entries.first { it.name == "xiaomi.app.module" }.parsedValue() as IntArray)
    }

    @Test fun `13 Ultra gets the camera app keys in full-size sessions only`() {
        assertEquals(false, XiaomiUltraRaw50.cameraAppKeysAllowed(fullSizeSession = false, device = "ishtar"))
        assertEquals(true, XiaomiUltraRaw50.cameraAppKeysAllowed(fullSizeSession = true, device = "ishtar"))
        assertEquals(true, XiaomiUltraRaw50.cameraAppKeysAllowed(fullSizeSession = false, device = "aurora"))
    }

    @Test fun `load drops single bad rows but keeps valid keys`() {
        val good = entry().toJson().toString()
        val bad = """{"n":"broken","t":"Nope","s":"request","v":"0","e":true}"""
        val json = """{"v":1,"entries":[$good,$bad]}"""
        val loaded = VendorKeyProfile.fromJson(json)
        assertEquals(listOf("vivo.control.forceSensorMode"), loaded.entries.map { it.name })
    }

    @Test fun `blank store loads empty without throwing`() {
        assertTrue(VendorKeyProfile.fromJson(null).isEmpty())
        assertTrue(VendorKeyProfile.fromJson("  ").isEmpty())
        assertFails { VendorKeyProfile.fromJson("{not json").entries }
    }

    @Test fun `preset names trim and reject blanks and odd characters`() {
        assertEquals("14-bit MediaTek", VendorKeyStore.cleanPresetName("  14-bit MediaTek "))
        assertFails { VendorKeyStore.cleanPresetName("   ") }
        assertFails { VendorKeyStore.cleanPresetName("a/b") }
        assertFails { VendorKeyStore.cleanPresetName("x".repeat(VendorKeyStore.MAX_PRESET_NAME_CHARS + 1)) }
    }

    @Test fun `preset merge adds only missing keys and never deletes`() {
        val lens = VendorKeyProfile(
            listOf(
                entry("vivo.control.forceSensorMode", VendorKeyType.INT, VendorKeyScope.SESSION, "1"),
                entry("lens.only", VendorKeyType.INT, VendorKeyScope.REQUEST, "2")
            )
        )
        val preset = VendorKeyProfile(
            listOf(
                entry("vivo.control.forceSensorMode", VendorKeyType.INT, VendorKeyScope.SESSION, "9"),
                entry("preset.only", VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "0.5")
            )
        )
        val merged = lens.mergedWith(preset)
        merged.validate()
        // Lens value wins on the shared name; preset-only key is appended.
        assertEquals("1", merged.entries.first { it.name == "vivo.control.forceSensorMode" }.value)
        assertEquals(
            listOf("lens.only", "preset.only", "vivo.control.forceSensorMode"),
            merged.entries.map { it.name }
        )
        // Merging an empty preset keeps every key (canonically sorted).
        assertEquals(
            lens.entries.map { it.name }.sorted(),
            lens.mergedWith(VendorKeyProfile()).entries.map { it.name }
        )
    }

    @Test fun `numeric tags validate and round trip like names`() {
        assertTrue(VendorKeyEntry.isNumericTag("0x80020000"))
        assertTrue(VendorKeyEntry.isNumericTag("0X1a"))
        assertFalse(VendorKeyEntry.isNumericTag("vivo.control.forceSensorMode"))
        assertFalse(VendorKeyEntry.isNumericTag("80020000"))
        assertFalse(VendorKeyEntry.isNumericTag("0x"))
        assertFalse(VendorKeyEntry.isNumericTag("0x123456789"))
        assertEquals(0x80020000.toInt(), VendorKeyEntry.numericTagValue("0x80020000"))
        assertEquals(null, VendorKeyEntry.numericTagValue("vivo.control.forceSensorMode"))
        val numeric = VendorKeyEntry("0x80020000", VendorKeyType.INT, VendorKeyScope.SESSION, "1")
        numeric.validate()
        assertEquals(numeric, VendorKeyProfile.fromJson(VendorKeyProfile(listOf(numeric)).toJson()).entries.single())
        assertTrue(VendorKeyEntry.isPlausibleName("0x80020000"))
        assertFails { entry(name = "0xZZ").validate() }
    }

    @Test fun `operating mode round trips and validates`() {
        assertEquals(0, VendorKeyProfile().operatingMode)
        assertEquals(37379, VendorKeyProfile.parseOperatingMode(" 37379 "))
        assertFails { VendorKeyProfile.parseOperatingMode("") }
        assertFails { VendorKeyProfile.parseOperatingMode("fast") }
        assertFails { VendorKeyProfile.parseOperatingMode("-1") }
        val profile = VendorKeyProfile(listOf(entry()), operatingMode = 37379)
        profile.validate()
        assertEquals(profile, VendorKeyProfile.fromJson(profile.toJson()))
        assertFails { VendorKeyProfile(listOf(entry()), operatingMode = -1).validate() }
        // Old backups without the field still load.
        assertEquals(0, VendorKeyProfile.fromJson("""{"v":1,"entries":[]}""").operatingMode)
    }

    @Test fun `summary labels rows for the settings editor`() {
        assertEquals(
            "vivo.control.forceSensorMode • Int32 • session • 1",
            entry().summary()
        )
        assertEquals(
            "x.oppo.tag • Float • request • 0.5 • OFF",
            entry("x.oppo.tag", VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "0.5", enabled = false).summary()
        )
    }

    @Test fun `scalar types parse their boxed values`() {
        assertEquals(7, VendorKeyEntry("a.b", VendorKeyType.INT, VendorKeyScope.REQUEST, "7").parsedValue())
        assertEquals(9L, VendorKeyEntry("a.b", VendorKeyType.LONG, VendorKeyScope.REQUEST, "9").parsedValue())
        assertEquals(0.5f, VendorKeyEntry("a.b", VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "0.5").parsedValue())
        assertEquals(true, VendorKeyEntry("a.b", VendorKeyType.BOOLEAN, VendorKeyScope.REQUEST, "true").parsedValue())
        assertEquals(1.toByte(), VendorKeyEntry("a.b", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1").parsedValue())
    }

    @Test fun `Xiaomi client name is a string and survives profile serialization`() {
        val client = entry("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING,
            VendorKeyScope.REQUEST, "com.android.camera")
        client.validate()
        assertEquals("com.android.camera", client.parsedValue())
        val profile = VendorKeyProfile(listOf(client))
        assertEquals(profile, VendorKeyProfile.fromJson(profile.toJson()))
        assertEquals("  camera client  ", VendorKeyType.STRING.parse("  camera client  "))
        assertFails { VendorKeyType.STRING.parse("x".repeat(VendorKeyType.MAX_VALUE_CHARS + 1)) }
    }

    @Test fun `mode-only profile can be exported while default is empty`() {
        assertTrue(VendorKeyProfile().isEmpty())
        val profile = VendorKeyProfile(operatingMode = 37379)
        assertFalse(profile.isEmpty())
        assertEquals(profile, VendorKeyProfile.fromJson(profile.toJson()))
    }

    @Test fun `out of range stored modes cannot wrap into another valid mode`() {
        for (mode in listOf("4295004675", "2147483648", "-1")) {
            assertEquals(0, VendorKeyProfile.fromJson(
                """{"v":1,"op":$mode,"entries":[]}""").operatingMode)
        }
    }

    @Test fun `mode-only import fills default but never overwrites an existing vendor mode`() {
        val incoming = VendorKeyProfile(operatingMode = 37379)
        assertEquals(37379, VendorKeyProfile().mergedWith(incoming).operatingMode)
        assertEquals(32769, VendorKeyProfile(operatingMode = 32769).mergedWith(incoming).operatingMode)
    }

    @Test fun `strict import rejects damaged rows duplicate aliases and unsupported versions`() {
        val bad = """{"v":1,"entries":[{"n":"broken"}]}"""
        assertFails { VendorKeyProfile.fromJson(bad, strict = true) }
        assertTrue(VendorKeyProfile.fromJson(bad).entries.isEmpty())
        val alias1 = entry(name = "0X80000001")
        val alias2 = entry(name = "0x80000001")
        val duplicate = VendorKeyProfile(listOf(alias1, alias2)).toJson()
        assertFails { VendorKeyProfile.fromJson(duplicate, strict = true) }
        assertEquals(1, VendorKeyProfile.fromJson(duplicate).entries.size)
        assertFails { VendorKeyProfile.fromJson("""{"v":2,"entries":[]}""") }
        assertFails { VendorKeyProfile.fromJson("""{"v":1,"op":1,"entries":[]}""", strict = true) }
    }

    @Test fun `tolerant load bounds the profile and strict import refuses excess keys`() {
        val oversized = VendorKeyProfile(List(40) { entry(name = "vendor.tag$it") }).toJson()
        assertEquals(32, VendorKeyProfile.fromJson(oversized).entries.size)
        assertFails { VendorKeyProfile.fromJson(oversized, strict = true) }
        assertFails { VendorKeyProfile.fromJson(" ".repeat(VendorKeyProfile.MAX_JSON_CHARS) + "{}") }
    }

    @Test fun `string limits include whitespace and accept empty strings while rejecting NUL`() {
        assertEquals("", VendorKeyType.STRING.parse(""))
        assertFails { VendorKeyType.STRING.parse(" ".repeat(VendorKeyType.MAX_VALUE_CHARS) + "x") }
        assertFails { VendorKeyType.STRING.parse("x\u0000y") }
        assertArrayEquals(byteArrayOf(-128, -1, 0, -1), VendorKeyType.BYTE_ARRAY.parse("-128,-1,0,255") as ByteArray)
    }

    @Test fun `JSON rejects ambiguous numbers duplicate fields and raw controls`() {
        for (number in listOf("01", "1.", "1e", "1e9999", "-")) {
            assertFails { VendorKeyJson.parseObject("{\"n\":$number}") }
        }
        assertFails { VendorKeyJson.parseObject("{\"n\":1,\"n\":2}") }
        assertFails { VendorKeyJson.parseObject("{\"n\":\"line\nline\"}") }
        assertEquals("\u000c", VendorKeyJson.parseObject("{\"n\":\"\\f\"}")["n"])
    }

    private fun assertFails(block: () -> Unit) {
        try {
            block()
        } catch (_: IllegalArgumentException) {
            return
        } catch (e: Exception) {
            throw AssertionError("Expected IllegalArgumentException, got $e")
        }
        throw AssertionError("Expected IllegalArgumentException, block passed")
    }
}
