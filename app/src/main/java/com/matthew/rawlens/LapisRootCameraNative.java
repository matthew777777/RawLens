// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens;

/** Loaded by the root worker only. No camera controls are changed by this query. */
public final class LapisRootCameraNative {
    public static native int[] activeSensorFormat();
    /** 4x4 block CFA -> Bayer, x4 sensor code scale: HGF-U network. Milliseconds; negative = rawr CPU fallback.
     * rgb: optional, 4 bytes per output pixel, the network's own RGB (one-step development); only valid when it ran. */
    public static native double hexaZoom(java.nio.ByteBuffer src,int width,int height,float black,java.nio.ByteBuffer dst,int zoom,java.nio.ByteBuffer rgb,float noiseScale) throws java.io.IOException;
    public static native double hexaReduced(java.nio.ByteBuffer src,int width,int height,float black,java.nio.ByteBuffer dst,boolean phaseFit,java.nio.ByteBuffer rgb,float noiseScale) throws java.io.IOException;
}
