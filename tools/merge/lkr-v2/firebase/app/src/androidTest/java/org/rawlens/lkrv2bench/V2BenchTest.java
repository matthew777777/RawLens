// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package org.rawlens.lkrv2bench;

import static org.junit.Assert.assertTrue;

import android.os.ParcelFileDescriptor;
import android.util.Log;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Runs /data/local/tmp/lkrv2fb/run.sh (pushed with the pack by Test Lab or adb) as the shell user; results in /sdcard/lkrv2fb_out. */
@RunWith(AndroidJUnit4.class)
public class V2BenchTest {
    @Test
    public void bench() throws Exception {
        ParcelFileDescriptor pfd = InstrumentationRegistry.getInstrumentation().getUiAutomation()
                .executeShellCommand("sh /data/local/tmp/lkrv2fb/run.sh");
        StringBuilder all = new StringBuilder();
        try (BufferedReader r = new BufferedReader(new InputStreamReader(new FileInputStream(pfd.getFileDescriptor())))) {
            for (String line; (line = r.readLine()) != null; ) { Log.i("LkrV2Bench", line); all.append(line).append('\n'); }
        }
        pfd.close();
        assertTrue("bench did not finish:\n" + all, all.toString().contains("DONE"));
    }
}
