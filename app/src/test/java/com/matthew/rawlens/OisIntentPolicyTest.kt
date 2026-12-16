// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraMetadata
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OisIntentPolicyTest {
    private val preview = CameraMetadata.CONTROL_CAPTURE_INTENT_PREVIEW
    private val still = CameraMetadata.CONTROL_CAPTURE_INTENT_STILL_CAPTURE
    private val zsl = CameraMetadata.CONTROL_CAPTURE_INTENT_ZERO_SHUTTER_LAG

    private val on = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
    private val off = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF

    @Test fun photonModeSendSemantics() {
        // Auto (PhotonCamera default): no key sent, HAL template decides.
        assertEquals(null, OisMode.AUTO.sendMode(tripodDetected = false))
        assertEquals(null, OisMode.AUTO.sendMode(tripodDetected = true))
        assertEquals(on, OisMode.ON.sendMode(tripodDetected = false))
        assertEquals(off, OisMode.OFF.sendMode(tripodDetected = false))
        assertEquals(on, OisMode.AUTO_TRIPOD.sendMode(tripodDetected = false))
        assertEquals(off, OisMode.AUTO_TRIPOD.sendMode(tripodDetected = true))
        assertEquals(OisMode.AUTO, OisMode.fromPref(null))
        assertEquals(OisMode.AUTO_TRIPOD, OisMode.fromPref("auto_tripod"))
        assertEquals(OisMode.AUTO, OisMode.fromPref("bogus"))
    }

    @Test fun recentresOnlyForConfirmedHiddenOisThatIsOn() {
        assertTrue(OisIntentPolicy.recentres(oisMode = OisMode.AUTO, oisAdvertised = false, hiddenConfirmed = true))
        assertTrue(OisIntentPolicy.recentres(oisMode = OisMode.ON, oisAdvertised = false, hiddenConfirmed = true))
        // Advertised OIS, a still-unconfirmed trial, or OIS Off: no re-centring mitigation.
        assertFalse(OisIntentPolicy.recentres(oisMode = OisMode.AUTO, oisAdvertised = true, hiddenConfirmed = true))
        assertFalse(OisIntentPolicy.recentres(oisMode = OisMode.AUTO, oisAdvertised = false, hiddenConfirmed = false))
        assertFalse(OisIntentPolicy.recentres(oisMode = OisMode.OFF, oisAdvertised = false, hiddenConfirmed = true))
    }

    @Test fun stillsKeepPreviewIntentOnlyOnRecentringLenses() {
        assertEquals(preview, OisIntentPolicy.stillIntent(oisMode = OisMode.AUTO, oisAdvertised = false, hiddenConfirmed = true))
        assertEquals(still, OisIntentPolicy.stillIntent(oisMode = OisMode.AUTO, oisAdvertised = true, hiddenConfirmed = false))
        assertEquals(still, OisIntentPolicy.stillIntent(oisMode = OisMode.OFF, oisAdvertised = false, hiddenConfirmed = true))
    }

    @Test fun stillsUsePreviewTemplateOnlyOnRecentringLenses() {
        assertEquals(CameraDevice.TEMPLATE_PREVIEW, OisIntentPolicy.stillTemplate(recentres = true))
        assertEquals(CameraDevice.TEMPLATE_STILL_CAPTURE, OisIntentPolicy.stillTemplate(recentres = false))
    }

    @Test fun repeatingStaysPreviewOnRecentringLensesSoCaptureNeverSwitchesIntent() {
        // RAW ZSL repeating normally advertises the ZSL intent...
        assertEquals(zsl, OisIntentPolicy.repeatingIntent(useRawZsl = true, includeRaw = true, profilePreviewIntent = false, recentres = false))
        // ...but on a re-centring lens it must match the still/AF-trigger PREVIEW intent.
        assertEquals(preview, OisIntentPolicy.repeatingIntent(useRawZsl = true, includeRaw = true, profilePreviewIntent = false, recentres = true))
        assertEquals(preview, OisIntentPolicy.repeatingIntent(useRawZsl = true, includeRaw = true, profilePreviewIntent = true, recentres = false))
        assertEquals(preview, OisIntentPolicy.repeatingIntent(useRawZsl = false, includeRaw = true, profilePreviewIntent = false, recentres = true))
    }

    @Test fun recentringLensesKeepPreviewAfForStills() {
        assertFalse(OisIntentPolicy.freezeStillFocus(recentres = true))
        assertTrue(OisIntentPolicy.freezeStillFocus(recentres = false))
    }
}
