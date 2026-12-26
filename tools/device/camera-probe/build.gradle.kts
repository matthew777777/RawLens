// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
plugins {
    id("com.android.application")
}

/** The scan, the probe and the lens stores are RawLens's own files: one copy, so formats cannot drift. */
val sharedSources = listOf(
    "RootSensorScan", "ReportedSettings", "SensorModeProbe", "SamsungOutput", "CameraDumpParser", "MtkImgsensorElf", "QcomSensorModule",
    "VendorKeys", "VendorKeyJson", "VendorKeyAndroid", "VendorKeyApply", "VendorKeyStore", "VendorSessionConfiguration",
    "VirtualLens", "LensRecipe", "VivoCameraGate", "SamsungRawCompatibility", "SamsungShot", "JpegBeside", "RawSizePreferenceStore", "RawFormatPreferenceStore", "PackedRawFormat", "EncodedVideoSettingsMigration",
    "SettingsBackup", "CrawFormat", "LensProfilesBackup", "LensListStore", "DngMetadataOverrides", "ProgramAeProfile",
    "Log", "LogcatFileWriter", "PackageSpoof", "CallerNames", "ForcedMode",
    "DeviceLensProfiles", "ProfileLensDistortion", "RawCrop", "SensorVideoMode", "PackedFrames", "VideoManualPolicy", "VendorSensorModePolicy", "OppoNativeFullRes", "XiaomiUltraRaw50",
)

/** Galaxies show cameras such as 50 and 52 only to apps with a Samsung name: -PsamsungName builds the probe under one. */
val samsungName = providers.gradleProperty("samsungName").isPresent

abstract class CopySharedSources : DefaultTask() {
    @get:InputFiles @get:PathSensitive(PathSensitivity.NAME_ONLY) abstract val sources: ConfigurableFileCollection
    @get:OutputDirectory abstract val outputDir: DirectoryProperty
    @get:Inject abstract val files: FileSystemOperations

    @TaskAction fun copy() {
        files.sync { from(sources); into(outputDir) }
    }
}

val copySharedSources = tasks.register<CopySharedSources>("copySharedSources") {
    val dir = rootProject.layout.projectDirectory.dir("app/src/main/java/com/matthew/rawlens")
    sources.from(fileTree(dir) { include(sharedSources.map { "**/$it.kt" }) })
}

android {
    namespace = "com.matthew.rawlens.probe"
    compileSdk = 37
    ndkVersion = "30.0.16248370"
    defaultConfig {
        applicationId = if (samsungName) "com.samsung.rawlens.probe" else "com.matthew.rawlens.probe"
        minSdk = 29
        targetSdk = 37
        versionCode = 100
        versionName = "1.99"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
        externalNativeBuild { cmake { arguments("-DCMAKE_BUILD_TYPE=Release") } }
    }
    buildTypes {
        release {
            // Small and only used for diagnosis: readable stack traces matter more than size.
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "4.4.5" } }
    lint { checkReleaseBuilds = false }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }
}

androidComponents.onVariants { variant ->
    // Testers' files say which version they are: camera-probe-release_1.29.apk.
    variant.outputs.forEach { it.outputFileName.set("camera-probe-${variant.name}_${it.versionName.get()}${if (samsungName) "-samsung" else ""}.apk") }
    variant.sources.kotlin?.addGeneratedSourceDirectory(copySharedSources, CopySharedSources::outputDir)
}

dependencies {
    // Same Material 3 version as RawLens.
    implementation("com.google.android.material:material:1.14.0")
    testImplementation("junit:junit:4.13.2")
    // The android.jar of unit tests only has empty org.json stubs.
    testImplementation("org.json:json:20261213")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}
