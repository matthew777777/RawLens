// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
plugins {
    id("com.android.application")
}

/** The scan, the probe and the lens stores are RawLens's own files: one copy, so formats cannot drift. */
val sharedSources = listOf(
    "RootSensorScan", "SensorModeProbe", "CameraDumpParser", "MtkImgsensorElf", "QcomSensorModule",
    "VendorKeys", "VendorKeyJson", "VendorKeyAndroid", "VendorKeyApply", "VendorKeyStore", "VendorSessionConfiguration",
    "VirtualLens", "LensRecipe", "VivoCameraGate", "SamsungRawCompatibility", "RawSizePreferenceStore", "RawFormatPreferenceStore", "PackedRawFormat", "EncodedVideoSettingsMigration",
    "SettingsBackup", "LensProfilesBackup", "LensListStore", "DngMetadataOverrides", "ProgramAeProfile",
    "Log", "LogcatFileWriter",
)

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
        applicationId = "com.matthew.rawlens.probe"
        minSdk = 29
        targetSdk = 37
        versionCode = 27
        versionName = "1.26"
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
    variant.sources.kotlin?.addGeneratedSourceDirectory(copySharedSources, CopySharedSources::outputDir)
}
