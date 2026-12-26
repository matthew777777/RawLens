// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class RawGpuCopyTest {
    @Test
    fun onlyTheProvenGpuUnlessForced() {
        assertEquals(true, RawGpuCopy.wanted("Adreno (TM) 830", null))
        for (other in listOf("Adreno (TM) 840", "Adreno (TM) 750", "Mali-G615 MC2", null)) assertEquals(false, RawGpuCopy.wanted(other, ""))
        assertEquals(true, RawGpuCopy.wanted("Mali-G615 MC2", "1"))
        assertEquals(false, RawGpuCopy.wanted("Adreno (TM) 830", "0"))
    }
}
