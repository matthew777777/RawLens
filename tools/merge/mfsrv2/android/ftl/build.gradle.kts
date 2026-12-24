// SPDX-License-Identifier: Apache-2.0
plugins { id("com.android.application") }
android {
    namespace = "org.mfsrv2.ftl"
    compileSdk = 37
    defaultConfig {
        applicationId = "org.mfsrv2.ftl"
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
