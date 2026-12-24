// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class QuickTileLabelTest {
    @Test fun capitalsBecomeWordsAndAcronymsStay() {
        mapOf("OFF" to "Off", "AE METER" to "AE meter", "RAW VF" to "RAW VF", "LK-R" to "LK-R", "LK-R v2" to "LK-R v2", "HDR+" to "HDR+",
            "D-LIGHTING" to "D-Lighting", "BURST 6" to "Burst 6", "JPEG+DNG" to "JPEG+DNG", "BGU·CPU" to "BGU·CPU",
            "10S" to "10 s", "35mm" to "35mm", "B&W" to "B&W", "N/A" to "N/A", "AF / AE" to "AF / AE", "×8" to "×8")
            .forEach { (stored, shown) -> assertEquals(shown, QuickTileLabel.pretty(stored)) }
    }
}
