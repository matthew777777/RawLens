package com.matthew.rawlens

import java.nio.ByteBuffer
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VfScreenCheckTest {
    private fun signal(mean: Long, max: Int = 1023) = VfInputSignal(max, 64, 1023, mean)

    @Test fun onlyRealLightIsJudged() {
        assertTrue(VfScreenCheck.telling(signal(200)))
        assertFalse(VfScreenCheck.telling(signal(64)))
        assertFalse("one hot pixel is no light", VfScreenCheck.telling(signal(66, max = 1023)))
        assertFalse("broken levels", VfScreenCheck.telling(VfInputSignal(500, 1023, 1023, 5000)))
    }

    @Test fun findsABlackPicture() {
        val w = 40; val h = 32
        val picture = ByteBuffer.allocate(w * h * 4)
        for (i in 0 until w * h) picture.put(i * 4 + 3, -1)
        assertTrue("alpha does not count", VfScreenCheck.black(picture, w, h))
        for (i in 0 until w * h * 4) if (i % 4 != 3) picture.put(i, 3)
        assertTrue(VfScreenCheck.black(picture, w, h))
        for (y in 16 until 24) for (x in 16 until 24) picture.put((y * w + x) * 4 + 1, 200.toByte())
        assertFalse("a lit part is a picture", VfScreenCheck.black(picture, w, h))
    }
}
