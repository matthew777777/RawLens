// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Test-only carrier for the headless LK-R v2 bench on Firebase Test Lab (no app code; the bench runs as the shell user).
plugins { id("com.android.application") }
android {
    namespace = "org.rawlens.lkrv2bench"
    compileSdk = 37
    defaultConfig {
        applicationId = "org.rawlens.lkrv2bench"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
}
dependencies {
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
