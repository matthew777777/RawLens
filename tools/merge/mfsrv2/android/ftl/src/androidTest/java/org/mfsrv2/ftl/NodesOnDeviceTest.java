// SPDX-License-Identifier: Apache-2.0
package org.mfsrv2.ftl;

import android.app.UiAutomation;
import android.os.ParcelFileDescriptor;
import android.util.Log;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;

/** Runs /data/local/tmp/mfsrv2/run.sh as the shell user (it may execute files there; the app may not). Logcat tag MFSRv2. */
@RunWith(AndroidJUnit4.class)
public class NodesOnDeviceTest {
    @Test
    public void nodes() throws Exception {
        UiAutomation ui = InstrumentationRegistry.getInstrumentation().getUiAutomation();
        ParcelFileDescriptor pfd = ui.executeShellCommand("sh /data/local/tmp/mfsrv2/run.sh");
        try (BufferedReader r = new BufferedReader(new InputStreamReader(new FileInputStream(pfd.getFileDescriptor())))) {
            for (String line; (line = r.readLine()) != null; ) Log.i("MFSRv2", line);
        }
        pfd.close();
    }
}
