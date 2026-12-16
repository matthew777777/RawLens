// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class OfflineFrameSelectionMergeIndexTest {
    @Test fun defaultReplaysLiveMergeFrames() {
        // Frames 1 and 4 were dropped by the live merge.
        val idx = listOf(2, -1, 0, 1, -1, 3)
        assertEquals(listOf(0, 2, 3, 5), OfflineFrameSelection().resolve(6, 8, idx))
    }

    @Test fun capKeepsReferenceFirstFrames() {
        val idx = listOf(3, 1, 0, 2)
        assertEquals(listOf(1, 2), OfflineFrameSelection().resolve(4, 2, idx))
    }

    @Test fun explicitCountStillEvenlySamples() {
        val idx = listOf(0, 1, 2, 3)
        assertEquals(BurstMergeTakes.evenSampleIndices(4, 2), OfflineFrameSelection(count = 2).resolve(4, 8, idx))
    }
}
