// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.mockito.Mockito.*

class CrawMetadataTest {
    private fun withJson(action: (MutableMap<String, Any>) -> Unit) {
        val written = linkedMapOf<String, Any>()
        mockConstruction(JSONObject::class.java) { json, _ ->
            `when`(json.getLong("timestamp")).thenReturn(1000L)
            `when`(json.getInt("width")).thenReturn(4096)
            `when`(json.getInt("height")).thenReturn(3072)
            doAnswer { invocation ->
                written[invocation.getArgument(0)] = invocation.getArgument<Boolean>(1)
                json
            }.`when`(json).put(anyString(), anyBoolean())
            doAnswer { invocation ->
                val value = invocation.getArgument<Any?>(1)
                requireNotNull(value) { "optional null entered JSON" }
                written[invocation.getArgument(0)] = value
                json
            }.`when`(json).put(anyString(), any<Any>())
        }.use {
            mockConstruction(JSONArray::class.java).use { action(written) }
        }
    }

    @Test fun `missing optional metadata still serializes matched frame`() = withJson { written ->
        CrawMetadata.frameValues("{}", 1000L, 900L, null, null,
            mapOf("aperture" to null, "digitalZoomRatio" to Float.NaN))
        assertEquals("unavailable", written["whiteBalanceSource"])
        assertFalse(written.containsKey("asShotNeutral"))
        assertFalse(written.containsKey("aperture"))
        assertFalse(written.containsKey("digitalZoomRatio"))
        assertEquals("100", written["timestamp"])
        assertEquals(true, written["metadataMatched"])
    }

    @Test fun `invalid vendor neutral uses RAW estimate without crashing`() = withJson { written ->
        CrawMetadata.frameValues("{}", 1000L, 900L, DoubleArray(3) { Double.NaN },
            FloatArray(4) { 1f }, emptyMap()) { doubleArrayOf(0.7451, 1.0, 0.3004) }
        assertEquals("rawEstimate", written["whiteBalanceSource"])
        assertTrue(written.containsKey("asShotNeutral"))
    }

    @Test fun `mismatched exposure is still rejected`() = withJson {
        assertThrows(IllegalArgumentException::class.java) {
            CrawMetadata.frameValues("{}", 999L, 900L, null, null, emptyMap())
        }
    }

    @Test fun `hot pixels follow the stored crop`() {
        val width = 100
        val indices = intArrayOf(5, 1 * width + 7, 3 * width + 2, 3 * width + 9, 9 * width)
        assertEquals("[[7,0],[2,2],[9,2]]", CrawMetadata.hotPixels(indices, width, top = 1, height = 3))
        assertEquals(null, CrawMetadata.hotPixels(indices, width, top = 20, height = 3))
        assertEquals("over the limit: not listed", null, CrawMetadata.hotPixels(indices, width, 0, 10, limit = 4))
    }

    @Test fun `members are appended once`() {
        assertEquals("""{"a":1,"k":[1]}""", CrawMetadata.withMember("""{"a":1}""", "k", "[1]"))
        assertEquals("""{"k":2}""", CrawMetadata.withMember("{}", "k", "2"))
        assertEquals("""{"k":0}""", CrawMetadata.withMember("""{"k":0}""", "k", "2"))
        assertEquals("{}", CrawMetadata.withMember("{}", "k", null))
    }
}
