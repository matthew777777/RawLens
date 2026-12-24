// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens;

import android.opengl.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import static android.opengl.GLES31.*;

/**
 * Headless phone check of the app's GlesLtm (see check.sh): every new program compiles on this
 * driver, the GPU grid and curve match the Kotlin twin (Ltm) on real scenes, and timings at
 * 12 and 50 MP. args: DIR SCENE:NIGHT...  (DIR holds ltm.glsl, agx_srgb8.glsl, SCENE.f16 = 2040x1530 RGBA16F)
 */
public final class LtmGlesCheck {
    static final int SW = 2040, SH = 1530;

    static int shader(int type, String src) {
        int s = glCreateShader(type); glShaderSource(s, src); glCompileShader(s);
        int[] ok = new int[1]; glGetShaderiv(s, GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) throw new Error(glGetShaderInfoLog(s));
        return s;
    }
    static int program(int... shaders) {
        int p = glCreateProgram(); for (int s : shaders) glAttachShader(p, s); glLinkProgram(p);
        int[] ok = new int[1]; glGetProgramiv(p, GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) throw new Error(glGetProgramInfoLog(p));
        return p;
    }
    static int tex(int w, int h) {
        int[] t = new int[1]; glGenTextures(1, t, 0); glBindTexture(GL_TEXTURE_2D, t[0]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, w, h); return t[0];
    }
    static double ms(long t) { return (System.nanoTime() - t) / 1e6; }
    static float half(short h) { return android.util.Half.toFloat(h); }

    public static void main(String[] args) throws Exception {
        String dir = args[0];
        EGLDisplay d = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY); int[] v = new int[2]; EGL14.eglInitialize(d, v, 0, v, 1);
        EGLConfig[] c = new EGLConfig[1];
        EGL14.eglChooseConfig(d, new int[]{EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE}, 0, c, 0, 1, v, 0);
        EGLContext x = EGL14.eglCreateContext(d, c[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        EGLSurface sf = EGL14.eglCreatePbufferSurface(d, c[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        EGL14.eglMakeCurrent(d, sf, sf, x);
        System.out.println(glGetString(GL_RENDERER) + " | " + glGetString(GL_VERSION) + " | half-float target: " +
            (glGetString(GL_EXTENSIONS).contains("GL_EXT_color_buffer_half_float") || glGetString(GL_EXTENSIONS).contains("GL_EXT_color_buffer_float")));

        // 1. Every program the change adds or alters compiles on this driver.
        long t = System.nanoTime();
        int vs = shader(GL_VERTEX_SHADER, VfGpuImport.INSTANCE.gpuVertexShader());
        program(vs, shader(GL_FRAGMENT_SHADER, VfGpuImport.INSTANCE.cpuFragmentShader(true)));
        program(vs, shader(GL_FRAGMENT_SHADER, VfGpuImport.INSTANCE.gpuFragmentShader()));
        String src = new String(Files.readAllBytes(Paths.get(dir, "agx_srgb8.glsl")))
            .replace("// PHOTO_CUBE", PhotoLutGl.Companion.getGlsl()).replace("// SIGMOID_FUNCTIONS",
                CameraToneBalance.INSTANCE.getGlsl() + "\n" + SigmoidDisplayTransform.INSTANCE.getGlsl() + "\n" + Aces2DisplayTransform.INSTANCE.getGlsl())
            .replace("// LTM_FUNCTIONS", GlesLtm.Companion.getAPPLY_GLSL());
        int n = 0;
        for (PhotoToneMapper m : PhotoToneMapper.values()) for (int l = 0; l < 2; l++) {
            String def = l == 1 ? "#define RAWLENS_LTM 1\n" : "";
            program(shader(GL_COMPUTE_SHADER, "#version 310 es\n" + m.specialize(def + "#define RAWLENS_STILL_SDR 1\n" + src)));
            program(shader(GL_COMPUTE_SHADER, "#version 310 es\n#define RAWLENS_JXL\n" + m.specialize(def + src.replace("binding = 1, rgba8", "binding = 1, rgba16f"))));
            n += 2;
        }
        System.out.printf(Locale.ROOT, "compiled 2 VF + %d photo programs in %.0f ms%n", n, ms(t));

        String body = new String(Files.readAllBytes(Paths.get(dir, "ltm.glsl")));
        int up = program(shader(GL_COMPUTE_SHADER, "#version 310 es\nprecision highp float;precision highp image2D;layout(local_size_x=8,local_size_y=8) in;" +
            "layout(rgba16f,binding=0) readonly uniform image2D s;layout(rgba16f,binding=1) writeonly uniform image2D o;uniform int k;uniform ivec2 size;" +
            "void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);if(p.x>=size.x||p.y>=size.y)return;imageStore(o,p,imageLoad(s,p/k));}"));
        int srcTex = tex(SW, SH);
        ShortBuffer pixels = ByteBuffer.allocateDirect(SW * SH * 8).order(ByteOrder.nativeOrder()).asShortBuffer();
        float[] lum = new float[SW * SH];
        for (int a = 1; a < args.length; a++) {
            String name = args[a].split(":")[0]; float night = Float.parseFloat(args[a].split(":")[1]);
            byte[] raw = Files.readAllBytes(Paths.get(dir, name + ".f16"));
            pixels.clear();
            ShortBuffer in = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer(); pixels.put(in); pixels.flip();
            for (int i = 0; i < SW * SH; i++) lum[i] = Ltm.INSTANCE.luminance(half(pixels.get(4 * i)), half(pixels.get(4 * i + 1)), half(pixels.get(4 * i + 2)));
            glBindTexture(GL_TEXTURE_2D, srcTex); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, SW, SH, GL_RGBA, GL_HALF_FLOAT, pixels);
            for (int k : new int[]{2, 4}) {
                int W = SW * k, H = SH * k;
                int scene = tex(W, H);
                glUseProgram(up); glBindImageTexture(0, srcTex, 0, false, 0, GL_READ_ONLY, GL_RGBA16F); glBindImageTexture(1, scene, 0, false, 0, GL_WRITE_ONLY, GL_RGBA16F);
                glUniform1i(glGetUniformLocation(up, "k"), k); glUniform2i(glGetUniformLocation(up, "size"), W, H);
                glDispatchCompute((W + 7) / 8, (H + 7) / 8, 1); glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT); glFinish();
                for (PhotoToneMapper m : new PhotoToneMapper[]{PhotoToneMapper.SIGMOID, PhotoToneMapper.AGX}) {
                    Ltm.Window window = Ltm.INSTANCE.window(m);
                    LtmSettings settings = new LtmSettings(Ltm.INSTANCE.autoStrength(m), 1f, 1f, 0f, 1f, 0.04f);
                    GlesLtm ltm = new GlesLtm(body);
                    double[] red = new double[9], sol = new double[9];
                    for (int r = 0; r < red.length; r++) {
                        glFinish(); t = System.nanoTime(); ltm.prepare(W, H); ltm.reduce(scene); glFinish(); red[r] = ms(t);
                        t = System.nanoTime(); ltm.solve(window, settings, night, -1f, 1f); glFinish(); sol[r] = ms(t);
                    }
                    // Pipelined like a live viewfinder: 10 frames queued, one wait.
                    glFinish(); t = System.nanoTime();
                    for (int r = 0; r < 10; r++) { ltm.prepare(W, H); ltm.reduce(scene); ltm.solve(window, settings, night, -1f, 1f); }
                    glFinish();
                    double both = ms(t) / 10;
                    // Reduce alone (its histograms grow unread here; the next solve below empties them).
                    glFinish(); t = System.nanoTime();
                    for (int r = 0; r < 10; r++) { ltm.prepare(W, H); ltm.reduce(scene); }
                    glFinish(); double red1 = ms(t) / 10;
                    ltm.solve(window, settings, night, -1f, 1f); glFinish();
                    ltm.prepare(W, H); ltm.reduce(scene); ltm.solve(window, settings, night, -1f, 1f); glFinish();
                    System.out.println(String.format(Locale.ROOT, "       pipelined ms/frame: reduce+solve %.2f, reduce %.2f -> solve %.2f", both, red1, both - red1));
                    float[] gpu = ltm.readCurve();
                    String line = String.format(Locale.ROOT, "%-6s %dx%d %-7s grid %dx%d | first reduce %.1f solve %.1f ms | median reduce %.2f solve %.2f ms | curve ch %.4f cs %.4f cap %.3f lo %.3f hi %.3f noise %.4f",
                        name, W, H, m, ltm.getGridWidth(), ltm.getGridHeight(), red[0], sol[0], med(red), med(sol), gpu[0], gpu[1], gpu[2], gpu[4], gpu[5], gpu[6]);
                    if (k == 2) {
                        final int kk = k;
                        Ltm.Grid g = Ltm.INSTANCE.reduce(W, H, (xx, yy) -> lum[(yy / kk) * SW + xx / kk]);
                        Ltm.Field f = Ltm.INSTANCE.solve(g, window, settings, night, -1f, null, 1f);
                        float[] cells = ltm.readCells(); double dm = 0, dq = 0, dn = 0;
                        for (int i = 0; i < g.getMean().length; i++) {
                            dm = Math.max(dm, Math.abs(cells[4 * i] - g.getMean()[i]));
                            dn = Math.max(dn, Math.abs(cells[4 * i + 2] - g.getNoise()[i]));
                        }
                        line += String.format(Locale.ROOT, "%n       twin: cells max diff mean %.2g (square unused) %.2g noise %.2g | curve ch %.4f cs %.4f cap %.3f lo %.3f hi %.3f noise %.4f",
                            dm, dq, dn, f.getHighlight(), f.getShadow(), f.getMaxLift(), f.getSceneLow(), f.getSceneHigh(), f.getNoise());
                    }
                    System.out.println(line);
                    ltm.close();
                }
                glDeleteTextures(1, new int[]{scene}, 0);
            }
        }
        int e = glGetError(); System.out.println(e == 0 ? "GL ok" : "GL error 0x" + Integer.toHexString(e));
        System.exit(0);
    }
    static double med(double[] v) { double[] s = Arrays.copyOfRange(v, 1, v.length); Arrays.sort(s); return s[s.length / 2]; }
}
