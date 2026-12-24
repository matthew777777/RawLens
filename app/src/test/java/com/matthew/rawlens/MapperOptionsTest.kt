// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MapperOptionsTest {
    private fun settings(mapper: PhotoToneMapper) = JpegOutputSettings(toneMapper = mapper)

    /** Every control must survive the range limits used when saving, and change something. */
    @Test fun everyOptionReadsBackWhatItWrites() {
        for (mapper in PhotoToneMapper.entries) for (option in MapperOptions.of(mapper)) {
            val s = settings(mapper)
            val name = "$mapper ${option.label}"
            when (option) {
                is MapperOption.Amount -> for (step in intArrayOf(0, option.steps / 3, option.steps))
                    assertEquals(name, step, option.step(option.write(s, option.value(step)).resolvedForPlatform()))
                is MapperOption.Choice -> for (i in option.choices.indices)
                    assertEquals(name, i, option.read(option.write(s, i).resolvedForPlatform()))
                is MapperOption.Toggle -> for (on in listOf(true, false))
                    assertEquals(name, on, option.read(option.write(s, on).resolvedForPlatform()))
            }
        }
    }

    @Test fun resetRestoresTheMapperAndKeepsTheOthersToneZones() {
        val mine = ToneZones(.2f, 0f, -.4f)
        val all = PhotoToneMapper.entries.fold(MapperZones()) { z, m -> z.with(m, mine) }
        for (mapper in PhotoToneMapper.entries) {
            val start = settings(mapper).copy(toneLook = ToneLookSettings(zones = all))
            var changed = start
            for (o in MapperOptions.of(mapper)) if (o is MapperOption.Amount) changed = o.write(changed, o.value(o.steps / 3))
            assertNotEquals(start, changed)
            assertEquals(start.copy(toneLook = start.toneLook.copy(zones = all.with(mapper, ToneZones()))), MapperOptions.reset(changed))
        }
    }

    /** Each option has one place in the panel: a slider, a look chip or Fine-tune. */
    @Test fun panelOffersEveryOptionOnce() {
        for (m in PhotoToneMapper.entries) {
            val rest = MapperOptions.of(m) - MapperOptions.presets(m).toSet() - MapperOptions.fineTune(m).toSet()
            assertEquals("$m ${rest.map { it.label }}", 2, rest.size)
        }
    }

    @Test fun allVisibleOpenDrtParametersAreOffered() {
        val labels = MapperOptions.of(PhotoToneMapper.OPENDRT).map { it.label }
        assertTrue(OpenDrtParam.entries.filter { !it.hidden }.all { it.label in labels })
    }
}
