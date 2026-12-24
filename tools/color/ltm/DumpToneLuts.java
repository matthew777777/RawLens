// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens;

import java.nio.*;
import java.nio.file.*;

/** Writes the app's own baked tone LUT (VfToneLut, sRGB, default settings) of each mapper: OUT/MAPPER.f32. */
public final class DumpToneLuts {
    public static void main(String[] args) throws Exception {
        JpegOutputSettings base = new JpegOutputSettings();
        java.lang.reflect.Method copy = null;
        for (java.lang.reflect.Method m : JpegOutputSettings.class.getMethods()) if (m.getName().equals("copy$default")) copy = m;
        java.lang.reflect.Field[] fields = JpegOutputSettings.class.getDeclaredFields();
        for (PhotoToneMapper mapper : PhotoToneMapper.values()) {
            // The settings class is immutable: set the one field on a fresh instance.
            JpegOutputSettings s = new JpegOutputSettings();
            java.lang.reflect.Field f = JpegOutputSettings.class.getDeclaredField("toneMapper");
            f.setAccessible(true); f.set(s, mapper);
            java.lang.reflect.Field p3 = JpegOutputSettings.class.getDeclaredField("displayP3");
            p3.setAccessible(true); p3.setBoolean(s, false);
            float[] lut = VfToneLut.INSTANCE.bake(s, 48, 48, false, () -> false);
            ByteBuffer b = ByteBuffer.allocate(lut.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            b.asFloatBuffer().put(lut);
            Files.write(Paths.get(args[0], mapper.name() + ".f32"), b.array());
            float[] grey = VfToneLut.INSTANCE.lookup(lut, new float[]{.18f, .18f, .18f}, 48, 48);
            System.out.println(mapper + " 0.18 -> " + java.util.Arrays.toString(grey));
        }
    }
}
