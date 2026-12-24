// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.vfpower;

import android.app.Activity;
import android.content.*;
import android.graphics.*;
import android.hardware.HardwareBuffer;
import android.hardware.camera2.*;
import android.hardware.camera2.params.*;
import android.media.*;
import android.opengl.*;
import android.os.*;
import android.util.Log;
import android.view.*;
import android.widget.FrameLayout;
import java.io.*;
import java.nio.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

/** Battery power per camera stream setup. Runs alone on the phone; CSV in the external files dir.
 *  Exposure is fixed and near black so the OLED panel shows the same in every case. */
public class Bench extends Activity {
    static final String TAG = "VfPower";
    static final String[] ALL = {"off", "isp", "isp_curve", "isp_hint30", "isp_15fps", "isp_gpulut", "raw16",
        "isp_raw16", "isp_raw16_1in10", "raw10", "isp_raw10"};
    FrameLayout root; HandlerThread ct; Handler ch; Thread worker;
    volatile boolean stop; BatteryManager bm; PrintWriter raw, sum;
    final AtomicInteger results = new AtomicInteger(), rawImages = new AtomicInteger(), glFrames = new AtomicInteger();

    @Override public void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        WindowManager.LayoutParams lp = getWindow().getAttributes(); lp.screenBrightness = 0.3f; getWindow().setAttributes(lp);
        root = new FrameLayout(this); root.setBackgroundColor(Color.BLACK); setContentView(root);
        bm = getSystemService(BatteryManager.class);
        ct = new HandlerThread("cam"); ct.start(); ch = new Handler(ct.getLooper());
        String c = getIntent().getStringExtra("cases");
        String[] cases = c == null ? ALL : c.split(",");
        int rounds = getIntent().getIntExtra("rounds", 3), settle = getIntent().getIntExtra("settle", 8), secs = getIntent().getIntExtra("secs", 25);
        worker = new Thread(() -> run(cases, rounds, settle, secs), "bench"); worker.start();
    }
    @Override protected void onPause() { super.onPause(); stop = true; }
    @Override protected void onDestroy() { super.onDestroy(); stop = true; }

    void run(String[] cases, int rounds, int settle, int secs) {
        try {
            File dir = getExternalFilesDir(null);
            sum = new PrintWriter(new FileWriter(new File(dir, "summary.csv")), true);
            raw = new PrintWriter(new FileWriter(new File(dir, "samples.csv")), true);
            sum.println("round,case,mW_mean,mW_median,mA_mean,volt,n,distinct,charge_uAh,capture_fps,raw_fps,gl_fps,temp_c,level,note");
            raw.println("round,case,t_ms,uA,mV");
            Thread.sleep(3000);
            for (int r = 0; r < rounds && !stop; r++) {
                List<String> order = new ArrayList<>(Arrays.asList(cases));
                Collections.shuffle(order, new Random(41 + r));
                for (String c : order) { if (stop) break; one(r, c, settle, secs); }
            }
            sum.println(stop ? "END,interrupted" : "END,complete");
        } catch (Throwable t) { Log.e(TAG, "bench", t); if (sum != null) sum.println("END,failed " + t); }
        finally { runOnUiThread(() -> { getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); finish(); }); }
    }
    Intent battery() { return registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED)); }

    void one(int round, String name, int settle, int secs) throws Exception {
        String note = ""; Rig rig = new Rig(name);
        try {
            try { rig.open(); } catch (Throwable t) { note = "SETUP " + t; Log.e(TAG, name, t); }
            if (note.isEmpty()) {
                sleep(settle * 1000L);
                results.set(0); rawImages.set(0); glFrames.set(0);
                long t0 = SystemClock.elapsedRealtime(), end = t0 + secs * 1000L;
                long q0 = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER);
                List<Double> mw = new ArrayList<>(); double ma = 0, mv = 0; Set<Long> distinct = new HashSet<>();
                while (!stop && SystemClock.elapsedRealtime() < end) {
                    Thread.sleep(500);
                    long ua = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW);
                    int v = battery().getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0);
                    raw.println(round + "," + name + "," + (SystemClock.elapsedRealtime() - t0) + "," + ua + "," + v);
                    distinct.add(ua); ma += Math.abs(ua) / 1000.0; mv += v; mw.add(Math.abs(ua) / 1000.0 * v / 1000.0);
                }
                double s = (SystemClock.elapsedRealtime() - t0) / 1000.0; int n = Math.max(1, mw.size());
                double mean = 0; for (double x : mw) mean += x; mean /= n; Collections.sort(mw);
                Intent bi = battery();
                if (bi.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0) note += "PLUGGED ";
                if (stop) note += "INTERRUPTED ";
                if (rig.reader != null && rawImages.get() == 0) note += "NO_RAW_FRAMES "; if (!name.equals("off") && results.get() == 0) note += "NO_RESULTS ";
                note += rig.note;
                sum.println(String.format(Locale.US, "%d,%s,%.0f,%.0f,%.1f,%.0f,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%s", round, name, mean,
                    mw.isEmpty() ? 0 : mw.get(mw.size() / 2), ma / n, mv / n, mw.size(), distinct.size(),
                    q0 - bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER),
                    results.get() / s, rawImages.get() / s, glFrames.get() / s,
                    bi.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0, bi.getIntExtra(BatteryManager.EXTRA_LEVEL, 0), note));
            } else sum.println(round + "," + name + ",,,,,,,,,,,,," + note.replace(',', ';'));
        } finally { rig.close(); }
        sleep(1500);
    }
    void sleep(long ms) throws InterruptedException { long e = SystemClock.elapsedRealtime() + ms; while (!stop && SystemClock.elapsedRealtime() < e) Thread.sleep(200); }

    class Rig {
        final String name; String note = ""; SurfaceView view; CameraDevice dev; CameraCaptureSession ses; ImageReader reader; Gl gl;
        Rig(String n) { name = n; }

        void open() throws Exception {
            boolean isp = name.startsWith("isp");
            CountDownLatch ready = new CountDownLatch(1);
            runOnUiThread(() -> {
                view = new SurfaceView(Bench.this);
                if (name.equals("isp_gpulut")) view.getHolder().setFixedSize(1080, 1440); else view.getHolder().setFixedSize(1440, 1080);
                view.getHolder().addCallback(new SurfaceHolder.Callback() {
                    public void surfaceCreated(SurfaceHolder h) {} public void surfaceDestroyed(SurfaceHolder h) {}
                    public void surfaceChanged(SurfaceHolder h, int f, int w, int hh) { ready.countDown(); } });
                int w = root.getWidth();
                root.addView(view, new FrameLayout.LayoutParams(w, w * 4 / 3, Gravity.CENTER));
            });
            if (!ready.await(5, TimeUnit.SECONDS)) throw new IOException("no surface");
            if (name.equals("off")) return;
            Surface screen = view.getHolder().getSurface();
            if (name.equals("isp_hint30")) screen.setFrameRate(30f, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE);
            CameraManager cm = getSystemService(CameraManager.class); String id = "0";
            CameraCharacteristics cc = cm.getCameraCharacteristics(id);
            Surface preview = null;
            if (isp) { if (name.equals("isp_gpulut")) { gl = new Gl(screen); preview = gl.input(); } else preview = screen; }
            if (name.contains("raw")) {
                int fmt = name.contains("raw10") ? ImageFormat.RAW10 : ImageFormat.RAW_SENSOR;
                android.util.Size best = null;
                android.util.Size[] sizes = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP).getOutputSizes(fmt);
                if (sizes == null) throw new IOException("format unsupported");
                for (android.util.Size s : sizes) if (best == null || s.getWidth() * (long) s.getHeight() > best.getWidth() * (long) best.getHeight()) best = s;
                note += best + " ";
                reader = ImageReader.newInstance(best.getWidth(), best.getHeight(), fmt, 10, HardwareBuffer.USAGE_CPU_READ_OFTEN); // GPU usage starves MT6878
                reader.setOnImageAvailableListener(rd -> { Image i; while ((i = rd.acquireNextImage()) != null) { i.close(); rawImages.incrementAndGet(); } }, ch);
            }
            CompletableFuture<CameraDevice> df = new CompletableFuture<>();
            cm.openCamera(id, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) { df.complete(d); }
                public void onDisconnected(CameraDevice d) { d.close(); df.completeExceptionally(new IOException("disconnected")); }
                public void onError(CameraDevice d, int e) { d.close(); df.completeExceptionally(new IOException("error " + e)); note += "CAMERA_ERROR" + e + " "; } }, ch);
            dev = df.get(8, TimeUnit.SECONDS);
            List<OutputConfiguration> outs = new ArrayList<>();
            if (preview != null) outs.add(new OutputConfiguration(preview));
            if (reader != null) outs.add(new OutputConfiguration(reader.getSurface()));
            CompletableFuture<CameraCaptureSession> sf = new CompletableFuture<>();
            dev.createCaptureSession(new SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outs, r -> ch.post(r), new CameraCaptureSession.StateCallback() {
                public void onConfigured(CameraCaptureSession s) { sf.complete(s); }
                public void onConfigureFailed(CameraCaptureSession s) { sf.completeExceptionally(new IOException("configure failed")); } }));
            ses = sf.get(8, TimeUnit.SECONDS);
            int period = name.endsWith("1in10") ? 10 : 1;
            List<CaptureRequest> reqs = new ArrayList<>();
            for (int k = 0; k < period; k++) {
                CaptureRequest.Builder q = dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                if (preview != null) q.addTarget(preview);
                if (reader != null && k == 0) q.addTarget(reader.getSurface());
                q.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                q.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
                q.set(CaptureRequest.SENSOR_SENSITIVITY, cc.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE).getLower());
                // MT6878 ignored the frame duration alone; an exposure this long leaves it no choice.
                q.set(CaptureRequest.SENSOR_EXPOSURE_TIME, name.equals("isp_15fps") ? 66_000_000L : 100_000L);
                q.set(CaptureRequest.SENSOR_FRAME_DURATION, name.equals("isp_15fps") ? 66_666_667L : 33_333_333L);
                if (name.equals("isp_curve")) {
                    float[] c = new float[128]; for (int i = 0; i < 64; i++) { c[2 * i] = i / 63f; c[2 * i + 1] = (float) Math.pow(i / 63.0, 1 / 2.2); }
                    q.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE);
                    q.set(CaptureRequest.TONEMAP_CURVE, new TonemapCurve(c, c, c));
                }
                reqs.add(q.build());
            }
            CameraCaptureSession.CaptureCallback cb = new CameraCaptureSession.CaptureCallback() {
                public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest q, TotalCaptureResult r) { results.incrementAndGet(); } };
            if (period == 1) ses.setRepeatingRequest(reqs.get(0), cb, ch); else ses.setRepeatingBurst(reqs, cb, ch);
        }
        void close() {
            try { if (ses != null) ses.close(); } catch (Throwable t) {}
            try { if (dev != null) dev.close(); } catch (Throwable t) {}
            SystemClock.sleep(700);
            if (gl != null) gl.close();
            if (reader != null) { ImageReader r = reader; ch.post(r::close); }
            CountDownLatch l = new CountDownLatch(1);
            runOnUiThread(() -> { root.removeAllViews(); l.countDown(); });
            try { l.await(2, TimeUnit.SECONDS); } catch (InterruptedException e) {}
        }
    }

    /** One pass: ISP frame -> 17^3 LUT -> screen. */
    class Gl {
        final HandlerThread t = new HandlerThread("gl"); final Handler h; SurfaceTexture st; Surface in; Throwable err;
        android.opengl.EGLDisplay d; android.opengl.EGLContext c; android.opengl.EGLSurface s; final float[] m = new float[16]; int mLoc;
        Gl(Surface out) throws Exception {
            t.start(); h = new Handler(t.getLooper()); CountDownLatch l = new CountDownLatch(1);
            h.post(() -> { try { init(out); } catch (Throwable e) { err = e; } l.countDown(); });
            l.await(); if (err != null) throw new IOException(err);
        }
        Surface input() { return in; }
        int shader(int type, String src) {
            int id = GLES30.glCreateShader(type); GLES30.glShaderSource(id, src); GLES30.glCompileShader(id);
            int[] ok = new int[1]; GLES30.glGetShaderiv(id, GLES30.GL_COMPILE_STATUS, ok, 0);
            if (ok[0] == 0) throw new RuntimeException(GLES30.glGetShaderInfoLog(id)); return id;
        }
        void init(Surface out) {
            d = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY); int[] v = new int[2]; EGL14.eglInitialize(d, v, 0, v, 1);
            android.opengl.EGLConfig[] cf = new android.opengl.EGLConfig[1]; int[] n = new int[1];
            EGL14.eglChooseConfig(d, new int[]{EGL14.EGL_RENDERABLE_TYPE, 0x40, EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_NONE}, 0, cf, 0, 1, n, 0);
            c = EGL14.eglCreateContext(d, cf[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
            s = EGL14.eglCreateWindowSurface(d, cf[0], out, new int[]{EGL14.EGL_NONE}, 0);
            if (!EGL14.eglMakeCurrent(d, s, s, c)) throw new RuntimeException("egl " + EGL14.eglGetError());
            int p = GLES30.glCreateProgram();
            GLES30.glAttachShader(p, shader(GLES30.GL_VERTEX_SHADER, "#version 300 es\nuniform mat4 m;out vec2 uv;void main(){vec2 q=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=(m*vec4(q,0.,1.)).xy;gl_Position=vec4(q*2.-1.,0.,1.);}"));
            GLES30.glAttachShader(p, shader(GLES30.GL_FRAGMENT_SHADER, "#version 300 es\n#extension GL_OES_EGL_image_external_essl3:require\nprecision mediump float;uniform samplerExternalOES cam;uniform mediump sampler3D lut;in highp vec2 uv;out vec4 o;void main(){o=vec4(texture(lut,texture(cam,uv).rgb*(16./17.)+.5/17.).rgb,1.);}"));
            GLES30.glLinkProgram(p); GLES30.glUseProgram(p); mLoc = GLES30.glGetUniformLocation(p, "m");
            GLES30.glUniform1i(GLES30.glGetUniformLocation(p, "cam"), 0); GLES30.glUniform1i(GLES30.glGetUniformLocation(p, "lut"), 1);
            int[] tx = new int[2]; GLES30.glGenTextures(2, tx, 0);
            ByteBuffer b = ByteBuffer.allocateDirect(17 * 17 * 17 * 4);
            for (int z = 0; z < 17; z++) for (int y = 0; y < 17; y++) for (int x = 0; x < 17; x++) b.put((byte) (x * 255 / 16)).put((byte) (y * 255 / 16)).put((byte) (z * 255 / 16)).put((byte) 255);
            b.flip(); GLES30.glActiveTexture(GLES30.GL_TEXTURE1); GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, tx[1]);
            GLES30.glTexImage3D(GLES30.GL_TEXTURE_3D, 0, GLES30.GL_RGBA8, 17, 17, 17, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, b);
            for (int k : new int[]{GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER}) GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, k, GLES30.GL_LINEAR);
            for (int k : new int[]{GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_TEXTURE_WRAP_R}) GLES30.glTexParameteri(GLES30.GL_TEXTURE_3D, k, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            st = new SurfaceTexture(tx[0]); st.setDefaultBufferSize(1440, 1080); in = new Surface(st);
            GLES30.glViewport(0, 0, 1080, 1440);
            st.setOnFrameAvailableListener(x -> {
                st.updateTexImage(); st.getTransformMatrix(m); GLES30.glUniformMatrix4fv(mLoc, 1, false, m, 0);
                GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3); EGL14.eglSwapBuffers(d, s); glFrames.incrementAndGet();
                int e = GLES30.glGetError(); if (e != 0) Log.e(TAG, "gl " + e);
            }, h);
        }
        void close() {
            CountDownLatch l = new CountDownLatch(1);
            h.post(() -> { try { st.setOnFrameAvailableListener(null); in.release(); st.release(); EGL14.eglMakeCurrent(d, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
                EGL14.eglDestroySurface(d, s); EGL14.eglDestroyContext(d, c); } catch (Throwable e) {} l.countDown(); });
            try { l.await(2, TimeUnit.SECONDS); } catch (InterruptedException e) {} t.quitSafely();
        }
    }
}
