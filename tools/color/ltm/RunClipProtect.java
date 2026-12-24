// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens;

import java.nio.*;
import java.nio.file.*;

/** Today's CPU clipping protection on raw float RGB files: W H FILE (rewritten in place). */
public final class RunClipProtect {
    public static void main(String[] a) throws Exception {
        int w = Integer.parseInt(a[0]), h = Integer.parseInt(a[1]);
        Path p = Paths.get(a[2]);
        ByteBuffer b = ByteBuffer.allocateDirect(w * h * 12).order(ByteOrder.nativeOrder());
        b.put(Files.readAllBytes(p)); b.rewind();
        System.out.println(p.getFileName() + " " + LocalHighlightCompression.INSTANCE.apply(b, w, h,
                new double[]{1, 0, 0, 0, 1, 0, 0, 0, 1}, 0.0, 0.85, 1.0));
        byte[] out = new byte[w * h * 12]; b.rewind(); b.get(out); Files.write(p, out);
        System.exit(0);
    }
}
