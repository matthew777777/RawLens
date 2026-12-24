// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
import java.io.File
import java.util.Properties
import java.util.zip.GZIPOutputStream
import javax.inject.Inject
import org.gradle.process.ExecOperations

plugins {
    id("com.android.application")
}

abstract class CompileSrpShaders : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val shaderDirectory: DirectoryProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val compiler: RegularFileProperty

    @get:OutputDirectory
    abstract val outputDirectory: DirectoryProperty

    @get:Inject
    abstract val execOperations: ExecOperations

    @TaskAction
    fun compile() {
        val sources = shaderDirectory.get().asFile.listFiles()
            .orEmpty().filter { it.extension == "comp" }.sortedBy { it.name }
        check(sources.isNotEmpty()) { "No SR pipeline shader sources found" }
        val destination = outputDirectory.get().dir("sr_spv").asFile
        destination.mkdirs()
        for (source in sources) {
            execOperations.exec {
                commandLine(
                    compiler.get().asFile.absolutePath,
                    "--target-env=vulkan1.0", "-fshader-stage=compute",
                    source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}.spv")
                )
            }
            // fp16-storage twin for MobileMerge's intermediate images (shaders marked srp:half).
            val text = source.readText()
            if (Regex("srp:half\\b").containsMatchIn(text)) execOperations.exec {
                commandLine(
                    compiler.get().asFile.absolutePath,
                    "--target-env=vulkan1.0", "-fshader-stage=compute", "-DSRP_HALF",
                    source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}_h.spv")
                )
            }
            // Per-op variants (shaders marked "srp:variants a b"): <name>_a.spv with -DSRP_V_A, so each pass only
            // carries its own registers and shared memory (Mali occupancy).
            Regex("srp:variants ([a-z0-9 ]+)").find(text)?.groupValues?.get(1)?.trim()?.split(Regex(" +"))?.forEach { v ->
                execOperations.exec {
                    commandLine(
                        compiler.get().asFile.absolutePath,
                        "--target-env=vulkan1.0", "-fshader-stage=compute", "-DSRP_V_${v.uppercase()}",
                        source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}_$v.spv")
                    )
                }
            }
            // Image twins of shaders outside srp:bda (marked "srp:img"): <name>_i.spv and, with per-op variants,
            // <name>_<v>_i.spv (-DSRP_IMG): output-sized arrays as flat R32F storage images (Adreno 2x, 192 MiB buffers).
            if (Regex("srp:img\\b").containsMatchIn(text)) {
                val variants = Regex("srp:variants ([a-z0-9 ]+)").find(text)?.groupValues?.get(1)?.trim()?.split(Regex(" +")).orEmpty()
                for (v in listOf("") + variants) execOperations.exec {
                    commandLine(
                        listOf(compiler.get().asFile.absolutePath, "--target-env=vulkan1.0", "-fshader-stage=compute", "-DSRP_IMG") +
                            (if (v.isEmpty()) emptyList() else listOf("-DSRP_V_${v.uppercase()}")) +
                            listOf(source.absolutePath, "-o",
                                destination.resolve("${source.nameWithoutExtension}${if (v.isEmpty()) "" else "_$v"}_i.spv").absolutePath)
                    )
                }
            }
            // Packed fp16 merge accumulators (rawr-style; shaders marked srp:halfacc).
            if (text.contains("srp:halfacc")) execOperations.exec {
                commandLine(
                    compiler.get().asFile.absolutePath,
                    "--target-env=vulkan1.0", "-fshader-stage=compute", "-DSRP_HALF_ACC",
                    source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}_a.spv")
                )
            }
            // Device-address twins (shaders marked srp:bda; _ab = with packed accumulators too): MFSR
            // buffers beyond maxStorageBufferRange (Adreno 128 MiB). Vulkan 1.2 SPIR-V (buffer_reference).
            if (text.contains("srp:bda")) {
                val twins = mutableListOf("_b" to listOf("-DSRP_BDA"))
                if (text.contains("srp:halfacc")) twins += "_ab" to listOf("-DSRP_BDA", "-DSRP_HALF_ACC")
                for ((suffix, defs) in twins) execOperations.exec {
                    commandLine(
                        listOf(compiler.get().asFile.absolutePath, "--target-env=vulkan1.2", "-fshader-stage=compute") +
                            defs + listOf(source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}$suffix.spv").absolutePath)
                    )
                }
                // Image twins (_i, _ai): the same arrays as flat R32 storage images, for GPUs without buffer device
                // address (old Adreno drivers); Vulkan 1.0 SPIR-V.
                val imgTwins = mutableListOf("_i" to listOf("-DSRP_IMG"))
                if (text.contains("srp:halfacc")) imgTwins += "_ai" to listOf("-DSRP_IMG", "-DSRP_HALF_ACC")
                for ((suffix, defs) in imgTwins) execOperations.exec {
                    commandLine(
                        listOf(compiler.get().asFile.absolutePath, "--target-env=vulkan1.0", "-fshader-stage=compute") +
                            defs + listOf(source.absolutePath, "-o", destination.resolve("${source.nameWithoutExtension}$suffix.spv").absolutePath)
                    )
                }
            }
        }
    }
}

// Use the pinned Android NDK's compiler: a fresh checkout needs neither
// a desktop Vulkan SDK nor precompiled files in the host proof build tree.
val compileSrpShaders = tasks.register<CompileSrpShaders>("compileSrpShaders") {
    shaderDirectory.set(rootProject.layout.projectDirectory.dir("tools/merge/sr-pipeline/src/main/cpp/shaders"))
    val host = when {
        System.getProperty("os.name").startsWith("Mac", ignoreCase = true) -> "darwin-x86_64"
        System.getProperty("os.name").startsWith("Windows", ignoreCase = true) -> "windows-x86_64"
        else -> "linux-x86_64"
    }
    val executable = if (host.startsWith("windows")) "glslc.exe" else "glslc"
    compiler.set(androidComponents.sdkComponents.ndkDirectory.map {
        it.file("shader-tools/$host/$executable")
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/srpspv"))
}

abstract class CompilePhotoRcdShader : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE)
    abstract val source: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE)
    abstract val compiler: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE)
    abstract val upstreamLicense: RegularFileProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE)
    abstract val notice: RegularFileProperty
    @get:InputFiles @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val generators: ConfigurableFileCollection
    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty
    @get:Inject abstract val execOperations: ExecOperations
    @TaskAction fun compile() {
        val root = outputDirectory.get().asFile
        val shaders = root.resolve("shaders/photo_rcd").apply { mkdirs() }
        execOperations.exec {
            commandLine("python3", source.get().asFile.parentFile.resolve("write_app_shaders.py").absolutePath,
                shaders.absolutePath, compiler.get().asFile.absolutePath)
        }
        val licenses = root.resolve("licenses/photo-rcd").apply { mkdirs() }
        upstreamLicense.get().asFile.copyTo(licenses.resolve("GPL-3.0.txt"), overwrite = true)
        notice.get().asFile.copyTo(licenses.resolve("NOTICE.txt"), overwrite = true)
    }
}
val compilePhotoRcdShader = tasks.register<CompilePhotoRcdShader>("compilePhotoRcdShader") {
    source.set(rootProject.layout.projectDirectory.file("tools/demosaic/photo-rcd/baseline.comp"))
    upstreamLicense.set(rootProject.layout.projectDirectory.file("tools/demosaic/photo-rcd/upstream/RawTherapee/LICENSE"))
    notice.set(rootProject.layout.projectDirectory.file("tools/demosaic/photo-rcd/NOTICE.txt"))
    generators.from("${rootProject.projectDir}/tools/demosaic/photo-rcd/write_app_shaders.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/build_variants.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/requirements_input_shaders.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/tile_local.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/frame_global/generate.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/frame_global/unroll.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/frame_global/rcd_frame_walk.comp.in",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/raw_cell_pack.comp",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/build_oracle.py",
        "${rootProject.projectDir}/tools/demosaic/photo-rcd/prepare_recording_candidate.py",
        "${rootProject.projectDir}/tools/demosaic/rcd-baseline/fast-20261026/vf_rcd_measured_200ms.comp")
    compiler.set(compileSrpShaders.flatMap { it.compiler })
    outputDirectory.set(layout.buildDirectory.dir("generated/photo-rcd-assets"))
}

// Version source of truth is version.properties. Every real assemble/bundle
// invocation bumps patch (2.0.99 -> 2.1.0) and versionCode by one, before the
// android block below consumes the values, so the APK just built already
// carries the new version in its manifest and file name.
val versionPropsFile = file("version.properties")
val versionProps = Properties().also {
    if (versionPropsFile.exists()) versionPropsFile.inputStream().use(it::load)
}
// -PtestVersionCode: install a frozen test build over a newer one without uninstalling it.
var appVersionCode = (project.findProperty("testVersionCode") ?: versionProps.getProperty("VERSION_CODE") ?: "1").toString().toInt()
var appVersionName = versionProps.getProperty("VERSION_NAME") ?: "1.0.0"
val isPackagingBuild = gradle.startParameter.taskNames.any {
    it.contains("assemble", ignoreCase = true) || it.contains("bundle", ignoreCase = true)
} && !gradle.startParameter.isDryRun
// F-Droid builds the fdroid flavor (`assembleFdroidRelease`, recipe
// `gradle: [fdroid]`). The flavor itself carries the code, manifest and
// native differences (productFlavors below); the two things AGP cannot
// vary per flavor, ABI splits and the version auto-bump, key off the
// requested tasks instead: an fdroid build freezes the version from
// version.properties and packages exactly one universal APK.
val isFdroidBuild = gradle.startParameter.taskNames.any { it.contains("fdroid", ignoreCase = true) }
// `-PfreezeVersion` builds a tagged release at exactly the committed version
// (no auto-bump), like F-Droid does.
val freezeVersion = isFdroidBuild || project.hasProperty("freezeVersion")
if (isPackagingBuild && !freezeVersion) {
    val parts = appVersionName.split(".").map(String::toInt)
    require(parts.size == 3 && parts.all { it >= 0 } && parts[2] <= 99) {
        "VERSION_NAME must be major.minor.patch with patch between 0 and 99"
    }
    val (major, minor, patch) = parts
    appVersionName = if (patch == 99) "$major.${minor + 1}.0"
        else "$major.$minor.${patch + 1}"
    appVersionCode += 1
    versionProps.setProperty("VERSION_CODE", appVersionCode.toString())
    versionProps.setProperty("VERSION_NAME", appVersionName)
    versionPropsFile.writer().use { versionProps.store(it, "Bumped automatically on assemble/bundle") }
    println("RawLens version: $appVersionName ($appVersionCode)")
}

android {
    providers.gradleProperty("halideProbeLibraries").orNull?.let {
        sourceSets.getByName("main").jniLibs.srcDir(it)
    }
    // Lint vital ran on every release build (Kotlin analysis over the whole app) and was the
    // slowest step: 10+ min on an 8 GB Mac. Run `./gradlew lint` explicitly when wanted.
    lint {
        checkReleaseBuilds = false
    }
    namespace = "com.matthew.rawlens"
    compileSdk = 37
    // Pinned so local, CI, and F-Droid builds use the same NDK.
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "com.matthew.rawlens"
        manifestPlaceholders["appLabel"] = "RawLens"
        // Floor is Android 10 (lowered from 11 on 2026-11-12 for a Poco M3
        // on Android 10; API 30+ call sites are SDK-guarded, but the camera
        // pipelines are not yet validated on 10). The startup VulkanSupport
        // gate informs users whose device fails it instead of failing
        // silently. The GPU record/RCD path additionally needs RGBA_FP16
        // HardwareBuffers (Android 13+); those call sites guard with
        // VulkanSupport.isFp16BufferSupported and fall back with a
        // user-visible status. Do not raise without re-checking.
        minSdk = 29
        targetSdk = 37
        versionCode = appVersionCode
        versionName = appVersionName
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // ARM-only app: every build (local, CI, store) ships arm64-v8a +
        // armeabi-v7a. x86/x86_64 emulator ABIs are excluded, so native
        // code (libjpeg-turbo, ncnn, Halide filters) is never compiled
        // for them. (This used to be F-Droid-only; from-source ncnn is
        // ~18MB per extra ABI, and the x86 libjpeg-turbo SIMD build
        // needs nasm, which dev machines often lack.)
        ndk {
            abiFilters.addAll(shippedAbis)
        }
        externalNativeBuild {
            cmake {
                // Force true CMake Release (-O3 -DNDEBUG, no debug info)
                // for every build type. AGP otherwise uses RelWithDebInfo
                // (-O2 -g) even for the release build type.
                arguments("-DCMAKE_BUILD_TYPE=Release")
                // JXL source: -PjxlSourceDir=<libjxl checkout> wins; else the
                // pinned third_party/libjxl submodule when checked out (F-Droid
                // builds it from there with submodules: true, no network);
                // else CMake fetches the pinned release. -PdisableJxl builds
                // the "not bundled" stub (offline builds).
                val jxlSubmodule = rootProject.file("third_party/libjxl")
                val jxlSource = project.findProperty("jxlSourceDir")?.toString()
                    ?: jxlSubmodule.takeIf { it.resolve("CMakeLists.txt").isFile }?.absolutePath
                if (jxlSource != null) {
                    arguments("-DLIBJXL_SOURCE_DIR=$jxlSource")
                }
                if (project.hasProperty("disableJxl")) {
                    arguments("-DRAWLENS_ENABLE_JXL=OFF")
                }
            }
        }
    }

    // Distribution channel. github (default): GitHub releases with the
    // in-app updater; its INTERNET / REQUEST_INSTALL_PACKAGES permissions
    // and FileProvider live in src/github/AndroidManifest.xml only.
    // fdroid: the F-Droid build: updater compiled out, no updater
    // permissions, native code from source only (no vendored ncnn/Halide
    // archives; ncnn from the pinned source tarball, Kotlin/legacy
    // fallbacks for the Halide filters). See docs/fdroid.md.
    flavorDimensions += "distribution"
    productFlavors {
        create("github") {
            dimension = "distribution"
            isDefault = true
            buildConfigField("boolean", "ENABLE_UPDATE_CHECK", "true")
        }
        create("fdroid") {
            dimension = "distribution"
            buildConfigField("boolean", "ENABLE_UPDATE_CHECK", "false")
            externalNativeBuild {
                cmake {
                    arguments("-DRAWLENS_PREBUILT_NATIVE=OFF")
                }
            }
        }
    }
    // GitHub build = LiteRT 2.x (LK-R in-loop UNet on the NPU, 2026-12-05; -PlitertOld = 1.4.2): no NnApiDelegate,
    // so the (hidden) portrait nets use the stub.
    val litert2 = !project.hasProperty("litertOld")
    // src/githubqnn: Hexagon runtime downloader (QnnRuntime, GitHub only; F-Droid never compiles it).
    sourceSets.getByName("github").apply {
        val dirs = if (litert2) listOf("src/fdroid/java", "src/githubqnn/java") else listOf("src/github/java", "src/githubqnn/java")
        java.setSrcDirs(dirs); kotlin.setSrcDirs(dirs)
    }
    // LiteRT dispatch libraries are dlopen'ed from a directory (lkrl_unet.cpp): extract native libraries.
    if (litert2) packaging.jniLibs.useLegacyPackaging = true

    buildFeatures {
        buildConfig = true
    }

    // Portrait networks are memory-mapped straight from the APK.
    androidResources {
        noCompress += "tflite"
    }

    // Per-ABI APK splits plus a universal APK. Devices download/install
    // only their ABI's native libraries (roughly half the native payload
    // of the universal APK); the universal APK remains the fallback the
    // older links expect. F-Droid builds (fdroid tasks requested, see
    // isFdroidBuild) disable splits: that channel ships exactly one
    // universal APK, and fdroidserver rejects more than one.
    splits {
        abi {
            isEnable = !isFdroidBuild && !project.hasProperty("arm64Only")
            reset()
            include("arm64-v8a", "armeabi-v7a")
            isUniversalApk = true
        }
    }

    signingConfigs {
        // CI/Play builds sign with a real key via environment:
        // RAWLENS_KEYSTORE, RAWLENS_KEY_ALIAS, RAWLENS_KEYSTORE_PASSWORD,
        // RAWLENS_KEY_PASSWORD. A RAWLENS_KEYSTORE path that does not exist
        // fails fast here instead of silently shipping a wrongly-signed
        // artifact. Everyone else falls back to the standard debug key
        // (see the release build type below), which the Android Gradle
        // plugin generates on demand, so a fresh checkout builds and
        // installs with no secret needed. (Pointing a custom signing config
        // at ~/.android/debug.keystore by hand broke fresh clones: that
        // file only exists after a debug build, so the very first
        // assembleRelease failed with "Keystore file ... not found".)
        val keystorePath = System.getenv("RAWLENS_KEYSTORE")
        if (!keystorePath.isNullOrBlank()) {
            create("releaseEnv") {
                val keystoreFile = file(keystorePath)
                if (!keystoreFile.exists()) {
                    error("RAWLENS_KEYSTORE points at a missing file: $keystorePath")
                }
                storeFile = keystoreFile
                storePassword = System.getenv("RAWLENS_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("RAWLENS_KEY_ALIAS")
                keyPassword = System.getenv("RAWLENS_KEY_PASSWORD")
            }
        }
    }

    val mfsrAlignmentCheck = project.findProperty("mfsrAlignmentCheck")?.toString()
    buildTypes {
        configureEach {
            buildConfigField("boolean", "MFSR_ALIGNMENT_CHECK", (mfsrAlignmentCheck == "v2").toString())
        }
        release {
            if (mfsrAlignmentCheck != null) {
                applicationIdSuffix = ".mfsraligncheck"
                manifestPlaceholders["appLabel"] = "RawLens Alignment Test"
            } else if (project.hasProperty("lapisStandalone")) {
                applicationIdSuffix = ".redmi"
                manifestPlaceholders["appLabel"] = "RawLens Redmi"
            }
            // R8 for every release (GitHub and F-Droid ship the same code):
            // dex 9.8 -> 1.4 MB. JNI entry points and layout-inflated views
            // are covered by proguard-rules.pro; enum names (stored in
            // preferences) survive as string constants. The mapping is
            // archived per version (archiveReleaseMapping below) so crash
            // stack traces can be retraced.
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Resource shrinking on: no getIdentifier/dynamic resource
            // lookups exist (audited 2026-10), so R8 can safely drop
            // unreferenced resources. Keep rules live in
            // res/raw/keep.xml if that ever changes.
            isShrinkResources = true
            isDebuggable = false
            isJniDebuggable = false
            // Signed with RAWLENS_KEYSTORE when provided, otherwise with the
            // auto-generated debug key: release stays installable straight
            // from a fresh clone (see signingConfigs above). Keep the
            // assignment a single-token line: fdroidserver deletes
            // `signingConfig = <token>` lines (and the signingConfigs block)
            // before building, so F-Droid gets an unsigned APK. A wrapped
            // `?:` expression would leave its second half behind, attached
            // to the line above, and break the script.
            val releaseSigning = signingConfigs.findByName("releaseEnv")
                ?: signingConfigs.getByName("debug")
            signingConfig = releaseSigning
            // Full ART optimization at install (vs quicken+JIT for debuggable)
            // plus CMake Release (-O3) native code. Force complete AOT on the
            // device after install with:
            //   adb shell cmd package compile -m speed -f com.matthew.rawlens
        }
        // Instrumented tests: release in every respect except R8. The device
        // tests reflect on private controller fields by name (soak, refactor
        // checks), which renaming would break; the minified APK itself gets
        // a smoke run per release instead.
        create("deviceTest") {
            initWith(getByName("release"))
            // Isolated opt-in package for synthetic headless RCD correctness;
            // installs cannot replace the user's normal camera application.
            if (project.hasProperty("photoRcdHeadless")) applicationIdSuffix = ".rcdcheck"
            if (project.hasProperty("mhcHeadless")) applicationIdSuffix = ".mhccheck"
            if (project.hasProperty("recordingToolsAudit")) applicationIdSuffix = ".recordingcheck"
            if (project.hasProperty("waveletCheck")) applicationIdSuffix = ".waveletcheck"
            if (project.hasProperty("lkrCheck")) applicationIdSuffix = ".lkrcheck"
            if (project.hasProperty("monoCheck")) applicationIdSuffix = ".monocheck"
            if (project.hasProperty("portraitCheck")) {
                applicationIdSuffix = ".portraitcheck"
                manifestPlaceholders["appLabel"] = "RawLens Portrait"
            }
            if (project.hasProperty("vfCheck")) applicationIdSuffix = ".vfcheck"
            // Isolated CRAW recording/VF cadence takes (CrawViewfinderTakeDeviceTest):
            // installs cannot replace the user's normal camera application.
            if (project.hasProperty("crawCheck")) applicationIdSuffix = ".crawcheck"
            // Isolated MFSR speed bench (MergeMemoryDeviceTest, 8/16-frame bursts headless).
            if (project.hasProperty("mfsrBench")) applicationIdSuffix = ".mfsrbench"
            if (project.hasProperty("stabCheck")) {
                applicationIdSuffix = ".stabcheck"
                manifestPlaceholders["appLabel"] = "RawLens Stab"
            }
            isMinifyEnabled = false
            // Resource shrinking requires code shrinking (AGP enforces
            // the pair); tests keep the full resource set instead.
            isShrinkResources = false
            matchingFallbacks += listOf("release")
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "4.4.5"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        // Merged-DNG writer unit tests serialize through the host TinyDNG
        // lib (same C sources as the Android rawLensDng target); on-device
        // code loads the APK's .so via System.loadLibrary instead.
        unitTests.all {
            // An explicit -Drawlens.dnglib=<path> is honored verbatim (a
            // missing file then fails loudly at System.load). Otherwise the
            // just-built host lib is passed only when it exists: on machines
            // without a C compiler the build step is skipped, and handing
            // tests a nonexistent path would only produce a confusing load
            // error (native-serialization tests skip themselves instead).
            val explicitLib = System.getProperty("rawlens.dnglib")
            val builtLib = dngTestLibFile.get().asFile
            if (explicitLib != null) {
                it.systemProperty("rawlens.dnglib", explicitLib)
            } else if (builtLib.isFile) {
                it.systemProperty("rawlens.dnglib", builtLib.absolutePath)
            }
        }
    }
    // On-device tests always run against release (CMake -O3): debug native
    // code is ~40x slower and cannot hold record-mode cadence, so debug
    // numbers never represent shipping performance.
    testBuildType = "deviceTest"



}

// R8 mapping per GitHub release: RawLens-<version>-release-mapping.txt.gz
// next to the githubRelease APK (attach it to the GitHub release) and a copy in release-mappings/
// at the repo root, which `clean` never touches. Retrace a crash with
//   retrace RawLens-<version>-release-mapping.txt stacktrace.txt
// (Android SDK cmdline-tools / R8).
val archiveReleaseMapping = tasks.register("archiveReleaseMapping") {
    description = "Saves the release R8 mapping (gzip) next to the APK and in release-mappings/."
    val mappingFile = layout.buildDirectory.file("outputs/mapping/githubRelease/mapping.txt")
    val apkDir = layout.buildDirectory.dir("outputs/apk/github/release")
    val archiveDir = rootProject.layout.projectDirectory.dir("release-mappings")
    val name = "RawLens-$appVersionName-release-mapping.txt.gz"
    inputs.file(mappingFile)
    outputs.file(apkDir.map { it.file(name) })
    doLast {
        val src = mappingFile.get().asFile
        val targets = listOf(apkDir.get().file(name).asFile, archiveDir.file(name).asFile)
        for (target in targets) {
            target.parentFile.mkdirs()
            GZIPOutputStream(target.outputStream()).use { out ->
                src.inputStream().use { it.copyTo(out) }
            }
        }
        println("R8 mapping saved: ${targets.joinToString { it.path }}")
    }
}
tasks.matching { it.name == "assembleGithubRelease" || it.name == "bundleGithubRelease" }.configureEach {
    finalizedBy(archiveReleaseMapping)
}

// The fdroid flavor must not ship the updater-only permissions (declared
// only in src/github/AndroidManifest.xml). Fails the build if they reach
// the merged fdroid manifest, so a future manifest refactor (or a library
// that declares them) cannot silently re-add them to F-Droid builds.
val checkFdroidPermissions = tasks.register("checkFdroidPermissions") {
    description = "Fails if updater-only permissions reached the fdroid release manifest."
    val mergedDir = layout.buildDirectory
        .dir("intermediates/merged_manifest/fdroidRelease/processFdroidReleaseMainManifest")
    doLast {
        // The output of processFdroidReleaseMainManifest, the task this
        // check finalizes. (merged_manifests/fdroidRelease is written later
        // by processFdroidReleaseManifest: stale or absent at this point.)
        val merged = mergedDir.get().asFile.walkTopDown()
            .firstOrNull { it.name == "AndroidManifest.xml" }
            ?: error("checkFdroidPermissions: merged fdroid release manifest not found")
        val leaked = listOf(
            "android.permission.INTERNET",
            "android.permission.REQUEST_INSTALL_PACKAGES",
            "androidx.core.content.FileProvider",
        ).filter { merged.readText().contains(it) }
        if (leaked.isNotEmpty()) {
            error("checkFdroidPermissions: updater-only entries in the fdroid manifest: $leaked")
        }
    }
}
tasks.matching { it.name == "processFdroidReleaseMainManifest" }.configureEach {
    finalizedBy(checkFdroidPermissions)
}

// Third-party notices: assets/licenses/index.json drives the in-app viewer
// (ThirdPartyLicenses.kt). Fails a release build when a runtime Maven
// artifact has no entry, an entry names a missing text, a bundled licence
// file is unreferenced, or a native library built by CMake lost its entry.
val checkThirdPartyLicenses = tasks.register("checkThirdPartyLicenses") {
    description = "Verifies assets/licenses/index.json covers every shipped dependency."
    val assetsDir = layout.projectDirectory.dir("src/main/assets")
    val indexFile = assetsDir.file("licenses/index.json")
    // Native code linked from CMake (no Maven metadata to check against).
    val requiredNative = listOf("rawr (RawrCam)", "RapidRAW", "PhotonCamera", "RawTherapee", "darktable",
        "Halide runtime", "TinyDNG", "miniz", "libjxl", "Highway", "Brotli", "skcms", "libjpeg-turbo",
        "Cinematic RAW Studio (.CRAW) encoder and decoder", "Handheld Multi-Frame Super-Resolution",
        "colour-demosaicing", "Magic Lantern", "libcamera (Raspberry Pi AGC)")
    val flavorClasspaths = listOf("github", "fdroid").associateWith { flavor ->
        configurations.named("${flavor}ReleaseRuntimeClasspath").flatMap { cfg ->
            cfg.incoming.resolutionResult.rootComponent.map { root ->
                val seen = LinkedHashSet<String>()
                val todo = ArrayDeque(listOf(root))
                while (todo.isNotEmpty()) {
                    for (dep in todo.removeFirst().dependencies) {
                        val r = dep as? org.gradle.api.artifacts.result.ResolvedDependencyResult ?: continue
                        val id = r.selected.id as? org.gradle.api.artifacts.component.ModuleComponentIdentifier
                        if (id != null && !seen.add("${id.group}:${id.module}")) continue
                        todo.add(r.selected)
                    }
                }
                seen.toList()
            }
        }
    }
    doLast {
        @Suppress("UNCHECKED_CAST")
        val index = groovy.json.JsonSlurper().parse(indexFile.asFile) as Map<String, Any?>
        @Suppress("UNCHECKED_CAST")
        val components = index["components"] as List<Map<String, Any?>>
        @Suppress("UNCHECKED_CAST")
        val app = index["app"] as Map<String, Any?>
        val problems = mutableListOf<String>()
        val referenced = mutableSetOf<String>()
        for (c in components + app) {
            @Suppress("UNCHECKED_CAST")
            for (t in c["texts"] as? List<String> ?: emptyList()) {
                referenced += t
                if (!assetsDir.file(t).asFile.isFile) problems += "${c["name"]}: missing text $t"
            }
            if (c !== app && (c["license"] as? String).isNullOrBlank()) problems += "${c["name"]}: no license"
        }
        assetsDir.dir("licenses").asFile.listFiles().orEmpty()
            .map { "licenses/${it.name}" }.filter { it != "licenses/index.json" && it !in referenced }
            .forEach { problems += "unreferenced licence file $it" }
        val names = components.map { it["name"] as String }.toSet()
        requiredNative.filter { it !in names }.forEach { problems += "native component without entry: $it" }
        fun matches(pattern: String, module: String): Boolean {
            val (pg, pa) = pattern.split(":", limit = 2)
            val (mg, ma) = module.split(":", limit = 2)
            fun part(p: String, v: String) = p == "*" || p == v ||
                (p.endsWith(".*") && (v == p.dropLast(2) || v.startsWith(p.dropLast(1))))
            return part(pg, mg) && part(pa, ma)
        }
        for ((flavor, modules) in flavorClasspaths) {
            @Suppress("UNCHECKED_CAST")
            val entries = components.filter { (it["flavor"] as String?).let { f -> f == null || f == flavor } }
            for (m in modules.get()) {
                @Suppress("UNCHECKED_CAST")
                val ok = entries.any { e -> (e["maven"] as? List<String>).orEmpty().any { matches(it, m) } }
                if (!ok) problems += "$flavor: runtime dependency $m has no licence entry"
            }
        }
        check(problems.isEmpty()) {
            "checkThirdPartyLicenses: update app/src/main/assets/licenses/index.json\n  " + problems.joinToString("\n  ")
        }
        println("checkThirdPartyLicenses: ${components.size} components, all runtime dependencies covered")
    }
}
tasks.matching { it.name == "preGithubReleaseBuild" || it.name == "preFdroidReleaseBuild" }.configureEach {
    dependsOn(checkThirdPartyLicenses)
}

dependencies {
    implementation("com.google.android.material:material:1.14.0")
    // Unified SR pipeline (Kotlin stages + SrpBridge JNI facade, single
    // truth with tools/merge/sr-pipeline; its native half builds as
    // libsrpipeline.so from the same sources via app CMake).
    implementation(project(":tools:sr-pipeline"))
    implementation("androidx.media3:media3-muxer:1.11.1")
    implementation("androidx.exifinterface:exifinterface:1.4.2")
    implementation("androidx.core:core-ktx:1.20.0")
    // Installs the Baseline Profile (src/main/baseline-prof.txt) at
    // first launch so startup code is AOT-compiled instead of JIT'd.
    implementation("androidx.profileinstaller:profileinstaller:1.4.1")
    // Portrait depth/person networks (LiteRT + NNAPI). github only: F-Droid
    // builds native code from source, so its PortraitNetsFactory is a stub.
    // -PlitertNpu (research, lkrcheck only): LiteRT 2.x CompiledModel + MediaTek NeuroPilot dispatch for
    // LiteRtNpuDeviceTest. 2.x keeps the Interpreter API PortraitNetsFactory uses. Never in release builds.
    // LiteRT 2.x pulls Google Play delivery / Play services libraries (AI packs: proprietary, unused here; the
    // GitHub app code is the F-Droid code): kept out of every GitHub configuration.
    configurations.matching { it.name.startsWith("github") }.configureEach {
        exclude(group = "com.google.android.play")
        exclude(group = "com.google.android.gms")
    }
    if (!project.hasProperty("litertOld")) {   // LK-R in-loop UNet (lkrl_unet.cpp dlopens libLiteRt.so)
        "githubImplementation"("com.google.ai.edge.litert:litert:2.4.1")
        "githubImplementation"("com.google.ai.edge.litert:litert-npu-runtime-mediatek:2.4.1")
        "githubImplementation"("com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.4.1")   // + QAIRT libs (not on Maven)
        "githubImplementation"("com.google.ai.edge.litert:litert-gpu:2.4.1")   // no-NPU fallback (lkrl_unet.cpp)
    } else {
        "githubImplementation"("com.google.ai.edge.litert:litert:1.4.2")
    }
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.mockito:mockito-core:5.25.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
}

// Register the producer with AGP so every variant's asset consumers wait
// for shader compilation, including packaging and lint on clean builds.
androidComponents.onVariants { variant ->
    variant.sources.assets?.addGeneratedSourceDirectory(
        compilePhotoRcdShader, CompilePhotoRcdShader::outputDirectory
    )
    variant.sources.assets?.addGeneratedSourceDirectory(
        compileSrpShaders, CompileSrpShaders::outputDirectory
    )
    // Preserve updater-compatible APK names in the standard output directory.
    // Split version codes above the universal APK's (see splits block):
    // a device that can run a split always picks it over the universal.
    for (output in variant.outputs) {
        val abi = output.filters.find {
            it.filterType ==
                com.android.build.api.variant.FilterConfiguration.FilterType.ABI
        }?.identifier
        val suffix = abi?.let { "-$it" }.orEmpty()
        output.outputFileName.set(output.versionName.map {
            "RawLens-$it-${variant.buildType}$suffix.apk"
        })
        if (abi == null) continue
        output.versionCode.set(
            appVersionCode + when (abi) {
                "arm64-v8a" -> 2
                "armeabi-v7a" -> 1
                else -> 0
            }
        )
    }
}

configurations.all {
    resolutionStrategy.eachDependency {
        if (requested.group == "androidx.core" && (requested.name == "core" || requested.name == "core-ktx")) {
            useVersion("1.9.0")
            because("runtime parity with 1.x releases: every shipped build ran on core 1.9.0; raising it is a separate, device-tested change")
        }
    }
}

// Host librawLensDng for JVM unit tests (built by :app:buildDngNativeHost
// via tools/dng/build_dng_native.sh; tests receive it through the
// rawlens.dnglib system property above when the file exists). The script
// compiles the pinned TinyDNG sources plus the JNI bridge for the host.
val hostOsName = System.getProperty("os.name").lowercase()
val isWindowsHost = "win" in hostOsName
val dngTestLibName = when {
    "mac" in hostOsName -> "librawLensDng.dylib"
    isWindowsHost -> "rawLensDng.dll"
    else -> "librawLensDng.so"
}
val dngTestLibDir = layout.buildDirectory.dir("dng-native")
val dngTestLibFile = dngTestLibDir.map { it.file(dngTestLibName) }
fun hasHostTool(name: String): Boolean {
    // File.pathSeparator, not a hardcoded ':', so PATH splits on Windows
    // (';') as well as Unix (':').
    val dirs = (System.getenv("PATH") ?: "").split(File.pathSeparator)
    return dirs.any { dir ->
        File(dir, name).canExecute() ||
            (isWindowsHost && File(dir, "$name.exe").canExecute())
    }
}
tasks.register<Exec>("buildDngNativeHost") {
    // Skipped (not failed) where no toolchain exists: the native
    // serialization tests skip themselves, and everything else stays green.
    onlyIf { hasHostTool("cc") && hasHostTool("bash") }
    val javaHome = System.getProperty("java.home")
    val plat = when {
        "mac" in hostOsName -> "darwin"
        isWindowsHost -> "win32"
        else -> "linux"
    }
    commandLine(
        "bash", rootDir.resolve("tools/dng/build_dng_native.sh").absolutePath,
        dngTestLibFile.get().asFile.absolutePath,
        "$javaHome/include", "$javaHome/include/$plat"
    )
}
tasks.matching { it.name.startsWith("test") && it.name.contains("UnitTest") }.configureEach {
    dependsOn("buildDngNativeHost")
}

// Fresh-clone regression guard: release signing must work on a machine that
// has never built before (no ~/.android/debug.keystore). Runs a nested,
// daemonless :app:validateSigningRelease with user.home redirected to a
// blank directory, so the only keystore AGP can use is one it generates
// itself. Portable: runs anywhere Gradle runs (Linux, macOS, Windows) via
// the wrapper script for the host OS. Not wired into check (it spawns a
// full nested configuration), so run it explicitly:
//   ./gradlew :app:verifyFreshCloneSigning
tasks.register<Exec>("verifyFreshCloneSigning") {
    description = "Fails if release signing needs a pre-existing keystore (fresh-clone regression)."
    group = "verification"
    val freshHome = layout.buildDirectory.dir("fresh-home-check").get().asFile
    doFirst {
        freshHome.deleteRecursively()
        freshHome.mkdirs()
    }
    workingDir(rootDir)
    // Blank the home dir at BOTH layers: the JVM property and the process
    // environment. Different dev envs resolve "home" through different
    // mechanisms (user.home property vs $HOME on Unix vs %USERPROFILE% on
    // Windows, in the JVM as well as in native tooling), so overriding only
    // one could leave the nested build staring at the real ~/.android with
    // its pre-existing debug.keystore, passing vacuously. With both blank,
    // whatever the platform consults, it finds an empty home.
    environment("HOME", freshHome.absolutePath)
    environment("USERPROFILE", freshHome.absolutePath)
    val nestedArgs = listOf(
        ":app:validateSigningRelease",
        "--no-daemon", // isolate: neither layer must leak into this build's daemon
        "--console=plain",
        "-Duser.home=${freshHome.absolutePath}",
        "--gradle-user-home", gradle.gradleUserHomeDir.absolutePath
    )
    if (isWindowsHost) {
        // ProcessBuilder cannot launch .bat directly; go through cmd.
        commandLine("cmd", "/c", (listOf(rootDir.resolve("gradlew.bat").absolutePath) + nestedArgs)
            .joinToString(" ") { "\"$it\"" })
    } else {
        commandLine(listOf(rootDir.resolve("gradlew").absolutePath) + nestedArgs)
    }
}

// MFSR bench builds compile only the bench test (other androidTest files may lag main-tree refactors).
if (project.hasProperty("mfsrBench")) {
    tasks.matching { it.name == "compileGithubDeviceTestAndroidTestKotlin" }.configureEach {
        (this as org.jetbrains.kotlin.gradle.tasks.KotlinCompile).exclude { f ->
            f.file.path.contains("/androidTest/") && f.file.name.endsWith("Test.kt") && f.file.name != "MergeMemoryDeviceTest.kt"
        }
    }
}
