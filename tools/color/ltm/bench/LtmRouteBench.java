// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens;

import android.opengl.*;
import android.os.Debug;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import static android.opengl.GLES31.*;

/** LTM grid on the phone: Kotlin, Vulkan or GLES, between the same full-size reduce and apply passes. See run.sh. */
public final class LtmRouteBench {
    static native String init(String dir, int w, int h, int winBytes);
    static native void glBlob(int target, int which, int bytes);
    static native void glImage();
    static native void vulkanSolve(int w, int h);
    static native double vulkanGpuMs();

    static final int W = Integer.getInteger("w", 4080), H = Integer.getInteger("h", 3060);
    static final int S = (Math.max(W, H) + 255) / 256, GW = W / S, GH = H / S, N = GW * GH;
    static int scene, out, program0, reduce, apply, gBlurX, gBlurY, gCurve;

    static int compute(String body) {
        int s = glCreateShader(GL_COMPUTE_SHADER); glShaderSource(s, "#version 310 es\n" + body); glCompileShader(s);
        int[] ok = new int[1]; glGetShaderiv(s, GL_COMPILE_STATUS, ok, 0); if (ok[0] == 0) throw new Error(glGetShaderInfoLog(s) + body);
        int p = glCreateProgram(); glAttachShader(p, s); glLinkProgram(p); glGetProgramiv(p, GL_LINK_STATUS, ok, 0); if (ok[0] == 0) throw new Error(glGetProgramInfoLog(p)); return p;
    }
    static int tex(int fmt, int w, int h, int filter) {
        int[] t = new int[1]; glGenTextures(1, t, 0); glBindTexture(GL_TEXTURE_2D, t[0]);
        if (fmt != 0) glTexStorage2D(GL_TEXTURE_2D, 1, fmt, w, h);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE); return t[0];
    }
    static int ssbo(int bytes) { int[] b = new int[1]; glGenBuffers(1, b, 0); glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[0]); if (bytes > 0) glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, null, GL_DYNAMIC_COPY); return b[0]; }
    static void bind(int i, int b) { glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, b); }
    static void gl(String at) { int e = glGetError(); if (e != 0) throw new Error(at + " 0x" + Integer.toHexString(e)); }

    static class Set { int cells, curve, ab; }
    static Set plain = new Set(), shared = new Set();
    static int tmp, hist, win;

    static void doReduce(Set s) {
        glUseProgram(reduce); glBindImageTexture(0, scene, 0, false, 0, GL_READ_ONLY, GL_RGBA16F); bind(0, s.cells);
        glDispatchCompute((GW + 7) / 8, (GH + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    }
    static void doApply(Set s) {
        glUseProgram(apply); glBindImageTexture(0, scene, 0, false, 0, GL_READ_ONLY, GL_RGBA16F); glBindImageTexture(1, out, 0, false, 0, GL_WRITE_ONLY, GL_RGBA8);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, s.ab); bind(3, s.curve); glDispatchCompute((W + 7) / 8, (H + 7) / 8, 1);
    }
    static final float[] log = new float[N], noise = new float[N];
    static final float[] both = new float[2 * N];
    static final ShortBuffer half = ByteBuffer.allocateDirect(N * 8).order(ByteOrder.nativeOrder()).asShortBuffer();
    static final FloatBuffer curveUp = ByteBuffer.allocateDirect(64).order(ByteOrder.nativeOrder()).asFloatBuffer();
    static final short[] halfRow = new short[N * 4];
    static Ltm.Window window; static LtmSettings settings = new LtmSettings();
    static double solveMs, waitMs;

    static void kotlinGrid(Set s) {
        long t0 = System.nanoTime();
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, s.cells);
        ByteBuffer m = (ByteBuffer) glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, N * 8, GL_MAP_READ_BIT);
        long t1 = System.nanoTime();
        m.order(ByteOrder.nativeOrder()).asFloatBuffer().get(both); glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        for (int i = 0; i < N; i++) { log[i] = both[2 * i]; noise[i] = both[2 * i + 1]; }
        Ltm.Field f = Ltm.INSTANCE.solve(new Ltm.Grid(GW, GH, S, log, noise), window, settings, 0f);
        float[] a = f.getA(), b = f.getB();
        for (int i = 0; i < N; i++) { halfRow[4 * i] = android.util.Half.toHalf(a[i]); halfRow[4 * i + 1] = android.util.Half.toHalf(b[i]); halfRow[4 * i + 3] = 0x3c00; }
        half.clear(); half.put(halfRow); half.flip();
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, s.ab); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GW, GH, GL_RGBA, GL_HALF_FLOAT, half);
        curveUp.clear(); curveUp.put(new float[]{f.getHighlight(), f.getShadow(), f.getMaxLift(), 0, f.getSceneLow(), f.getSceneHigh(), f.getNoise(), 0}); curveUp.flip();
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, s.curve); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 32, curveUp);
        waitMs = (t1 - t0) / 1e6; solveMs = (System.nanoTime() - t1) / 1e6;
    }
    static void glesGrid(Set s) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, hist); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 5120 * 4, zeros);
        bind(0, s.cells); bind(1, tmp); bind(2, hist); bind(3, s.curve); bind(4, win);
        glUseProgram(gBlurX); glDispatchCompute((GW + 63) / 64, GH, 1); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glBindImageTexture(0, s.ab, 0, false, 0, GL_WRITE_ONLY, GL_RGBA16F);
        glUseProgram(gBlurY); glDispatchCompute((GW + 63) / 64, GH, 1); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glUseProgram(gCurve); glDispatchCompute(1, 1, 1); glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    static final ByteBuffer zeros = ByteBuffer.allocateDirect(5120 * 4);

    static final String[] NAMES = {"none", "kotlin", "vulkan", "gles"};
    /** {wall ms, thread CPU ms, process CPU ms}. "none" is reduce + apply with a grid already there. */
    static double[] frame(int route) {
        glFinish(); long c = Debug.threadCpuTimeNanos(), p = android.os.Process.getElapsedCpuTime(), t = System.nanoTime();
        Set s = route == 2 ? shared : plain; doReduce(s);
        if (route == 1) kotlinGrid(s); else if (route == 2) vulkanSolve(GW, GH); else if (route == 3) glesGrid(s);
        doApply(s); glFinish(); long t2 = System.nanoTime();
        return new double[]{(t2 - t) / 1e6, (Debug.threadCpuTimeNanos() - c) / 1e6, android.os.Process.getElapsedCpuTime() - p};
    }
    static float[] curve(Set s) { glBindBuffer(GL_SHADER_STORAGE_BUFFER, s.curve); FloatBuffer f = ((ByteBuffer) glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 32, GL_MAP_READ_BIT)).order(ByteOrder.nativeOrder()).asFloatBuffer(); float[] r = new float[8]; f.get(r); glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); return r; }
    static byte[] pixels() { int[] fb = new int[1]; glGenFramebuffers(1, fb, 0); glBindFramebuffer(GL_FRAMEBUFFER, fb[0]); glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out, 0);
        ByteBuffer b = ByteBuffer.allocateDirect(1024 * 1024 * 4); glReadPixels(W / 2 - 512, H / 2 - 512, 1024, 1024, GL_RGBA, GL_UNSIGNED_BYTE, b); byte[] r = new byte[b.capacity()]; b.get(r); glDeleteFramebuffers(1, fb, 0); return r; }
    static double med(double[] v) { double[] s = v.clone(); Arrays.sort(s); return s[s.length / 2]; }

    public static void main(String[] args) throws Exception {
        String dir = args[0]; int n = Integer.parseInt(args[1]), gap = Integer.parseInt(args[2]);
        System.load(dir + "/libroute.so");
        EGLDisplay d = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY); int[] v = new int[2]; EGL14.eglInitialize(d, v, 0, v, 1); EGLConfig[] c = new EGLConfig[1];
        EGL14.eglChooseConfig(d, new int[]{EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE}, 0, c, 0, 1, v, 0);
        EGLContext x = EGL14.eglCreateContext(d, c[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        EGLSurface sf = EGL14.eglCreatePbufferSurface(d, c[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0); EGL14.eglMakeCurrent(d, sf, sf, x);
        long t = System.nanoTime(); window = Ltm.INSTANCE.window(PhotoToneMapper.SIGMOID); double windowMs = (System.nanoTime() - t) / 1e6;
        float[] slope = window.getSlope(); FloatBuffer wb = ByteBuffer.allocateDirect(16 + slope.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        wb.put(new float[]{window.getLow(), window.getHigh(), 1, 1}).put(slope).flip(); int winBytes = wb.capacity() * 4;
        t = System.nanoTime(); String gpu = init(dir, GW, GH, winBytes); double vkInit = (System.nanoTime() - t) / 1e6;
        String grid = new String(Files.readAllBytes(Paths.get(dir, "grid.glsl")));
        double sigma = .04 * GW / 2; String head = "#define GW " + GW + "\n#define GH " + GH + "\n#define R " + (int) Math.ceil(3 * sigma) + "\n#define SIGMA " + sigma + "\n#define AB_LAYOUT rgba16f, binding = 0\n";
        t = System.nanoTime(); gBlurX = compute(head + "#define PASS 0\n" + grid); gBlurY = compute(head + "#define PASS 1\n" + grid); gCurve = compute(head + "#define PASS 2\n" + grid); double glInit = (System.nanoTime() - t) / 1e6;
        String light = "precision highp float;precision highp int;precision highp image2D;precision highp sampler2D;float light(vec3 c){return log2(max(dot(c,vec3(.2722287,.6740818,.0536895)),0.0)+1.0/16384.0)+2.4739312;}\n";
        program0 = compute("precision highp float;precision highp image2D;layout(local_size_x=8,local_size_y=8) in;layout(rgba16f,binding=0) writeonly uniform image2D o;void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);vec2 q=vec2(p)*4080.0/float(" + W + ");float e=(q.x+.2*q.y<2100.?-4.2+q.y/2500.:2.6-q.y/5600.)+.2*sin(q.x*.9)*sin(q.y*.7);imageStore(o,p,vec4(vec3(.18*exp2(e))*vec3(1.1,1.0,.8),1));}");
        reduce = compute(light + "layout(local_size_x=8,local_size_y=8) in;layout(rgba16f,binding=0) readonly uniform image2D s;layout(std430,binding=0) writeonly buffer O{vec2 o[];};const int S=" + S + ";const ivec2 M=ivec2(" + (W - 1) + "," + (H - 1) + ");"
            + "void main(){ivec2 g=ivec2(gl_GlobalInvocationID.xy);if(g.x>=" + GW + "||g.y>=" + GH + ")return;float m=0.,d=0.;ivec2 b=g*S;"
            + "for(int y=0;y<S;y+=2)for(int x=0;x<S;x+=2){ivec2 p=b+ivec2(x,y);float a=light(imageLoad(s,p).rgb),e=light(imageLoad(s,min(p+ivec2(1,0),M)).rgb),f=light(imageLoad(s,min(p+ivec2(0,1),M)).rgb),h=light(imageLoad(s,min(p+1,M)).rgb);m+=a+e+f+h;d+=abs(a-e-f+h);}"
            + "o[g.y*" + GW + "+g.x]=vec2(m/float(S*S),d*4.0/float(S*S)*.62665);}");
        apply = compute(light + "layout(local_size_x=8,local_size_y=8) in;layout(rgba16f,binding=0) readonly uniform image2D s;layout(rgba8,binding=1) writeonly uniform image2D o;uniform sampler2D ab;layout(std430,binding=3) readonly buffer C{float ch,cs,cap,ct,lo,hi,no,pad;};"
            + "void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);if(p.x>=" + W + "||p.y>=" + H + ")return;vec3 c=imageLoad(s,p).rgb;float l=light(c);vec2 k=texture(ab,(vec2(p)+.5)/vec2(" + GW * S + "," + GH * S + ")).rg;float x=k.x*l+k.y;"
            + "float g=x>=0.?x/(1.+ch*x)-x:min(x/(1.-cs*x)-x,cap);c*=exp2(g);imageStore(o,p,vec4(pow(c/(1.+c),vec3(1./2.2)),1));}");
        scene = tex(GL_RGBA16F, W, H, GL_NEAREST); out = tex(GL_RGBA8, W, H, GL_NEAREST);
        plain.cells = ssbo(N * 8); plain.curve = ssbo(64); plain.ab = tex(GL_RGBA16F, GW, GH, GL_LINEAR); tmp = ssbo(N * 8); hist = ssbo(5120 * 4);
        win = ssbo(winBytes); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, winBytes, wb);
        shared.cells = ssbo(0); glBlob(GL_SHADER_STORAGE_BUFFER, 0, N * 8); shared.curve = ssbo(0); glBlob(GL_SHADER_STORAGE_BUFFER, 1, 64);
        int w2 = ssbo(0); glBlob(GL_SHADER_STORAGE_BUFFER, 2, winBytes); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, winBytes, wb); shared.ab = tex(0, 0, 0, GL_LINEAR); glImage(); gl("setup");
        glUseProgram(program0); glBindImageTexture(0, scene, 0, false, 0, GL_WRITE_ONLY, GL_RGBA16F); glDispatchCompute((W + 7) / 8, (H + 7) / 8, 1); glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT); glFinish(); gl("scene");
        System.out.printf(Locale.ROOT, "%s %dx%d grid %dx%d | one-time: mapper window %.1f ms, Vulkan init %.1f ms, GLES grid programs %.1f ms%n", gpu, W, H, GW, GH, windowMs, vkInit, glInit);
        byte[][] px = new byte[4][]; StringBuilder first = new StringBuilder("first run  ");
        for (int r = 1; r < 4; r++) { double[] f = frame(r); first.append(String.format(Locale.ROOT, " %s %.1f ms", NAMES[r], f[0])); if (r == 1) first.append(String.format(Locale.ROOT, " (solve %.1f)", solveMs)); px[r] = pixels(); System.out.println(NAMES[r] + " curve " + Arrays.toString(curve(r == 2 ? shared : plain))); }
        System.out.println(first); gl("first");
        for (int r = 2; r < 4; r++) { int mx = 0; long sum = 0; for (int i = 0; i < px[1].length; i++) { int df = Math.abs((px[1][i] & 255) - (px[r][i] & 255)); mx = Math.max(mx, df); sum += df; } System.out.printf(Locale.ROOT, "%s vs kotlin, 1024x1024 crop: max %d/255 mean %.3f%n", NAMES[r], mx, sum / (double) px[1].length); }
        double[][] wall = new double[4][n], cpu = new double[4][n], proc = new double[4][n]; double[] sol = new double[n], wt = new double[n], gp = new double[n];
        int[] order = {0, 1, 2, 3};
        for (int i = 0; i < n; i++) for (int k = 0; k < 4; k++) { int r = order[(k + i) % 4]; if (gap > 0) Thread.sleep(gap); double[] f = frame(r); wall[r][i] = f[0]; cpu[r][i] = f[1]; proc[r][i] = f[2]; if (r == 1) { sol[i] = solveMs; wt[i] = waitMs; } if (r == 2) gp[i] = vulkanGpuMs(); }
        System.out.printf("median of %d, %d ms pause%n", n, gap);
        for (int r = 0; r < 4; r++) { double[] dl = new double[n]; for (int i = 0; i < n; i++) dl[i] = wall[r][i] - wall[0][i]; double[] s = wall[r].clone(); Arrays.sort(s);
            System.out.printf(Locale.ROOT, "  %-7s total %7.2f ms (p10 %.2f p90 %.2f)  grid adds %6.2f ms  thread CPU %5.2f  process CPU %.1f mean%s%n", NAMES[r], med(wall[r]), s[n / 10], s[n * 9 / 10], med(dl), med(cpu[r]), Arrays.stream(proc[r]).average().getAsDouble(),
                r == 1 ? String.format(Locale.ROOT, "  [wait for reduce %.2f, solve+upload %.2f]", med(wt), med(sol)) : r == 2 ? String.format(Locale.ROOT, "  [GPU grid %.2f]", med(gp)) : ""); }
        gl("end"); System.exit(0);
    }
}
